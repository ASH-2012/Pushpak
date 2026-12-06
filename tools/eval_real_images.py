#!/usr/bin/env python3
"""Measurement 9: does the flight detector find real people in aerial search-and-rescue images?

Dataset mode. Each annotated person is shown to the detector the way the scout's camera frames a
scene: a 320 x 240 window (the scout camera's size) cut from the image at its own resolution, with
the person placed at a random but seeded position fully inside it. A person larger than 80 % of the
window is scaled down until they fit, and that is recorded. Each window then goes through exactly
the flight pipeline of perception_node: padded to a square, rotated to the angles in
pushpak_params.yaml (12), YOLOv8n at 416 px, person class only, confidence at least 0.40, boxes
mapped back through the inverse rotation, centres outside the window dropped, detections merged
within 30 px. The same window also goes through one plain pass with no rotations, as in E15.

A person counts as found when a detection's centre lies inside their box. A detection inside
another annotated person's box is neither a find nor a false alarm; a detection inside nobody's
box is a false alarm. Background windows, cut where no annotated person overlaps, give false
alarms on empty ground.

Reported: people found, overall, by the dataset's pose class (SARD has a lying class) and by size
(the longer side of the box in window pixels), for the flight pipeline and the plain pass; the
median confidence of people found; false alarms in person windows and background windows. Every
person is one CSV row, and up to --save-missed windows of missed people are saved as images.

Photos mode (--photos DIR): your own photos, each scaled whole into a 320 x 240 frame. The tag
before the first underscore of a file name says what the photo holds: cover0_..., cover25_...,
cover50_..., cover75_... (one person, about that much of them covered) or empty_... (nobody). For
each tag: photos with a detection and the highest confidences; every photo is also saved with its
detections drawn, so each result can be checked by eye.

The dataset is read in YOLO layout: data.yaml with the class names, and images/ plus labels/ per
split (ROOT/test/images or ROOT/images/test). Only the box annotations are used; every class
counts as a person.

Runs inside the container (YOLO weights, cv2, ultralytics, PyYAML, navigation_brain):
  python3 tools/eval_real_images.py bags/datasets/sard --splits test --out bags/m9_sard
  python3 tools/eval_real_images.py --photos bags/m9_photos --out bags/m9_photos_result
"""

import argparse
import csv
import json
import math
import os
import sys
import time
from pathlib import Path

import numpy as np

TOOLS = Path(__file__).resolve().parent
REPO = TOOLS.parent
PARAMS = REPO / 'src' / 'drone_bringup' / 'config' / 'pushpak_params.yaml'
sys.path.insert(0, str(REPO / 'src' / 'navigation_brain'))

WIN_W, WIN_H = 320, 240          # the scout camera's frame
FILL = 0.8                       # a person larger than this share of the window is scaled down
MERGE_PX = 30.0                  # perception_node's merge distance
SIZE_BUCKETS = ((0, 24, '< 24 px'), (24, 48, '24-48 px'), (48, 96, '48-96 px'), (96, math.inf, '>= 96 px'))
IMAGE_EXT = {'.jpg', '.jpeg', '.png', '.bmp'}


# ---------------------------------------------------------------- the flight pipeline

def flight_settings(path=PARAMS):
    """perception_node's angles, image size and threshold from the params file: what is flown."""
    import yaml
    with open(path) as f:
        p = yaml.safe_load(f)['perception_node']['ros__parameters']
    return [int(a) for a in p['tta_angles_deg']], int(p['imgsz']), float(p['conf_threshold'])


def to_np(x):
    return x.cpu().numpy() if hasattr(x, 'cpu') else np.asarray(x)


def result_boxes(res):
    """[(x1, y1, x2, y2, conf)] of the person class from one Ultralytics result."""
    boxes = getattr(res, 'boxes', None)
    if boxes is None or len(to_np(boxes.conf)) == 0:
        return []
    xyxy, conf, cls = to_np(boxes.xyxy), to_np(boxes.conf), to_np(boxes.cls)
    return [(float(b[0]), float(b[1]), float(b[2]), float(b[3]), float(c))
            for b, c, k in zip(xyxy.reshape(-1, 4), conf.reshape(-1), cls.reshape(-1)) if int(k) == 0]


def flight_detect(model, bgr, angles, imgsz, conf, device=None):
    """perception_node's _yolo_worker on one frame: [(cx, cy, w, h, conf)] in frame pixels."""
    from navigation_brain.perception_core import TTADetection, TTARotation
    h, w = bgr.shape[:2]
    s, ox, oy = TTARotation.compute_square_padding(w, h)
    padded = TTARotation.create_square_padded_image(bgr, s, ox, oy)
    batch, mats = [], []
    for angle in angles:
        img, m = TTARotation.rotate_image(padded, angle, s)
        batch.append(img)
        mats.append(m)
    kw = {'device': device} if device is not None else {}
    results = model.predict(source=batch, imgsz=imgsz, conf=conf, classes=[0], verbose=False, **kw)
    cands = []
    for res, m in zip(results, mats):
        for x1, y1, x2, y2, c in result_boxes(res):
            if c < conf:
                continue
            cx, cy, bw, bh = TTARotation.map_rotated_bbox_to_original(x1, y1, x2, y2, m, ox, oy)
            if TTARotation.is_point_inside_image(cx, cy, w, h):
                cands.append(TTADetection(cx=cx, cy=cy, width=bw, height=bh, confidence=c))
    merged = TTARotation.merge_detections(cands, distance_threshold=MERGE_PX)
    return [(d.cx, d.cy, d.width, d.height, d.confidence) for d in merged]


def plain_detect(model, bgr, imgsz, conf, device=None):
    """One pass with no rotations (E15's plain column): [(cx, cy, w, h, conf)]."""
    kw = {'device': device} if device is not None else {}
    res = model.predict(source=bgr, imgsz=imgsz, conf=conf, classes=[0], verbose=False, **kw)
    return [((x1 + x2) / 2, (y1 + y2) / 2, x2 - x1, y2 - y1, c)
            for x1, y1, x2, y2, c in result_boxes(res[0]) if c >= conf]


# ---------------------------------------------------------------- dataset

def class_names(root):
    """Class names from data.yaml (list or {id: name}), or None."""
    import yaml
    for name in ('data.yaml', 'data.yml'):
        p = Path(root) / name
        if p.is_file():
            names = (yaml.safe_load(p.read_text()) or {}).get('names')
            if isinstance(names, dict):
                return [str(names[k]) for k in sorted(names, key=int)]
            if isinstance(names, list):
                return [str(n) for n in names]
    return None


def split_dirs(root, split):
    """(images, labels) folders of a split in either YOLO layout, or None."""
    root = Path(root)
    for images, labels in ((root / split / 'images', root / split / 'labels'),
                           (root / 'images' / split, root / 'labels' / split)):
        if images.is_dir() and labels.is_dir():
            return images, labels
    return None


def read_labels(path, img_w, img_h):
    """YOLO label lines -> [(class_id, x1, y1, x2, y2)] in pixels; polygon lines give their bounding box."""
    out = []
    for line in Path(path).read_text().splitlines():
        parts = line.split()
        if len(parts) < 5:
            continue
        try:
            cls = int(float(parts[0]))
            vals = [float(v) for v in parts[1:]]
        except ValueError:
            continue
        if len(vals) == 4:
            cx, cy, bw, bh = vals
            x1, x2 = (cx - bw / 2) * img_w, (cx + bw / 2) * img_w
            y1, y2 = (cy - bh / 2) * img_h, (cy + bh / 2) * img_h
        elif len(vals) >= 6 and len(vals) % 2 == 0:
            xs, ys = vals[0::2], vals[1::2]
            x1, x2, y1, y2 = min(xs) * img_w, max(xs) * img_w, min(ys) * img_h, max(ys) * img_h
        else:
            continue
        x1, y1 = max(0.0, x1), max(0.0, y1)
        x2, y2 = min(float(img_w), x2), min(float(img_h), y2)
        if x2 - x1 >= 1 and y2 - y1 >= 1:
            out.append((cls, x1, y1, x2, y2))
    return out


def list_images(images_dir):
    return sorted(p for p in Path(images_dir).iterdir() if p.suffix.lower() in IMAGE_EXT)


# ---------------------------------------------------------------- windows and scoring

def person_window(box, img_w, img_h, rng, win_w=WIN_W, win_h=WIN_H, fill=FILL):
    """(scale, x0, y0): scale the image by `scale` (<= 1), then the window at (x0, y0) holds the box."""
    x1, y1, x2, y2 = box
    scale = min(1.0, fill * win_w / max(x2 - x1, 1e-9), fill * win_h / max(y2 - y1, 1e-9))
    sw, sh = img_w * scale, img_h * scale
    bx1, by1, bx2, by2 = x1 * scale, y1 * scale, x2 * scale, y2 * scale
    lo_x, hi_x = max(0, math.ceil(bx2) - win_w), min(math.floor(bx1), max(0, math.floor(sw) - win_w))
    lo_y, hi_y = max(0, math.ceil(by2) - win_h), min(math.floor(by1), max(0, math.floor(sh) - win_h))
    if lo_x > hi_x or lo_y > hi_y:
        return None
    return scale, int(rng.integers(lo_x, hi_x + 1)), int(rng.integers(lo_y, hi_y + 1))


def overlaps(a, b):
    return min(a[2], b[2]) > max(a[0], b[0]) and min(a[3], b[3]) > max(a[1], b[1])


def background_window(boxes, img_w, img_h, rng, win_w=WIN_W, win_h=WIN_H, tries=50):
    """(x0, y0) of a window that overlaps no annotated box, or None."""
    if img_w < win_w or img_h < win_h:
        return None
    for _ in range(tries):
        x0, y0 = int(rng.integers(0, img_w - win_w + 1)), int(rng.integers(0, img_h - win_h + 1))
        if not any(overlaps(b, (x0, y0, x0 + win_w, y0 + win_h)) for b in boxes):
            return x0, y0
    return None


def cut(bgr, scale, x0, y0, win_w=WIN_W, win_h=WIN_H):
    """The window from the image scaled by `scale`, padded with black if the image is smaller."""
    import cv2
    img = bgr if scale == 1.0 else cv2.resize(bgr, (max(1, round(bgr.shape[1] * scale)),
                                                     max(1, round(bgr.shape[0] * scale))),
                                              interpolation=cv2.INTER_AREA)
    win = img[y0:y0 + win_h, x0:x0 + win_w]
    if win.shape[0] != win_h or win.shape[1] != win_w:
        pad = np.zeros((win_h, win_w, 3), dtype=img.dtype)
        pad[:win.shape[0], :win.shape[1]] = win
        win = pad
    return np.ascontiguousarray(win)


def to_window(box, scale, x0, y0):
    return (box[0] * scale - x0, box[1] * scale - y0, box[2] * scale - x0, box[3] * scale - y0)


def inside(cx, cy, box):
    return box[0] <= cx <= box[2] and box[1] <= cy <= box[3]


def score_window(dets, target, others):
    """(found, best confidence on the target, false alarms). Boxes are in window pixels."""
    best, false = None, 0
    for cx, cy, _w, _h, c in dets:
        if target is not None and inside(cx, cy, target):
            best = c if best is None else max(best, c)
        elif not any(inside(cx, cy, b) for b in others):
            false += 1
    return best is not None, best, false


def size_bucket(box):
    side = max(box[2] - box[0], box[3] - box[1])
    for lo, hi, name in SIZE_BUCKETS:
        if lo <= side < hi:
            return name
    return SIZE_BUCKETS[-1][2]


def summarise(rows, key):
    """{group: {'people', 'flight', 'plain', 'flight_median_conf'}} for rows grouped by row[key]."""
    groups = {}
    for r in rows:
        g = groups.setdefault(r[key], {'people': 0, 'flight': 0, 'plain': 0, '_conf': []})
        g['people'] += 1
        g['flight'] += int(r['flight_found'])
        g['plain'] += int(r['plain_found'])
        if r['flight_found']:
            g['_conf'].append(r['flight_conf'])
    for g in groups.values():
        conf = g.pop('_conf')
        g['flight_median_conf'] = float(np.median(conf)) if conf else None
    return groups


# ---------------------------------------------------------------- the two modes

def evaluate_dataset(model, root, splits, detect, rng, max_images=None, bg_per_image=1,
                     save_missed=0, out_dir=None, log=print):
    """detect(window) -> (flight_dets, plain_dets). Returns (person rows, background rows, notes)."""
    import cv2
    names = class_names(root)
    people, background, notes = [], [], {'images': 0, 'unlabelled_images': 0, 'unplaceable': 0,
                                          'image_sizes': {}, 'missing_splits': []}
    saved = 0
    for split in splits:
        dirs = split_dirs(root, split)
        if dirs is None:
            notes['missing_splits'].append(split)
            continue
        images_dir, labels_dir = dirs
        images = list_images(images_dir)
        if max_images:
            images = images[:max_images]
        for n_img, path in enumerate(images, 1):
            label = labels_dir / f'{path.stem}.txt'
            if not label.is_file():
                notes['unlabelled_images'] += 1
                continue
            bgr = cv2.imread(str(path))
            if bgr is None:
                notes['unlabelled_images'] += 1
                continue
            img_h, img_w = bgr.shape[:2]
            size = f'{img_w}x{img_h}'
            notes['image_sizes'][size] = notes['image_sizes'].get(size, 0) + 1
            notes['images'] += 1
            labels = read_labels(label, img_w, img_h)
            boxes = [b[1:] for b in labels]
            for k, (cls, *box) in enumerate(labels):
                placed = person_window(box, img_w, img_h, rng)
                if placed is None:
                    notes['unplaceable'] += 1
                    continue
                scale, x0, y0 = placed
                win = cut(bgr, scale, x0, y0)
                target = to_window(box, scale, x0, y0)
                others = [to_window(b, scale, x0, y0) for j, b in enumerate(boxes) if j != k]
                flight, plain = detect(win)
                f_found, f_conf, f_false = score_window(flight, target, others)
                p_found, p_conf, p_false = score_window(plain, target, others)
                pose = names[cls] if names and 0 <= cls < len(names) else str(cls)
                people.append({'split': split, 'image': path.name, 'person': k, 'pose': pose,
                               'size_px': round(max(target[2] - target[0], target[3] - target[1]), 1),
                               'size': size_bucket(target), 'scaled': scale < 1.0, 'scale': round(scale, 3),
                               'flight_found': f_found, 'flight_conf': f_conf, 'flight_false': f_false,
                               'plain_found': p_found, 'plain_conf': p_conf, 'plain_false': p_false})
                if not f_found and saved < save_missed and out_dir is not None:
                    save_window(win, flight, target, Path(out_dir) / 'missed' / f'{split}_{path.stem}_{k}.jpg')
                    saved += 1
            for _ in range(bg_per_image):
                spot = background_window(boxes, img_w, img_h, rng)
                if spot is None:
                    continue
                win = cut(bgr, 1.0, *spot)
                flight, plain = detect(win)
                background.append({'split': split, 'image': path.name, 'x0': spot[0], 'y0': spot[1],
                                   'flight_false': len(flight), 'plain_false': len(plain),
                                   'flight_best': max((d[4] for d in flight), default=None)})
            if n_img % 50 == 0:
                log(f'  {split}: {n_img}/{len(images)} images, {len(people)} people so far')
    return people, background, notes


def photo_tag(name):
    stem = Path(name).stem.lower()
    return stem.split('_', 1)[0] if '_' in stem else 'untagged'


def fit_to_frame(bgr, win_w=WIN_W, win_h=WIN_H):
    """The whole photo scaled into a win_w x win_h frame, aspect kept, black bars if needed."""
    import cv2
    h, w = bgr.shape[:2]
    s = min(win_w / w, win_h / h)
    nw, nh = max(1, round(w * s)), max(1, round(h * s))
    img = cv2.resize(bgr, (nw, nh), interpolation=cv2.INTER_AREA)
    frame = np.zeros((win_h, win_w, 3), dtype=bgr.dtype)
    x0, y0 = (win_w - nw) // 2, (win_h - nh) // 2
    frame[y0:y0 + nh, x0:x0 + nw] = img
    return frame


def evaluate_photos(photo_dir, detect, out_dir=None):
    import cv2
    rows = []
    for path in list_images(photo_dir):
        bgr = cv2.imread(str(path))
        if bgr is None:
            continue
        frame = fit_to_frame(bgr)
        flight, plain = detect(frame)
        rows.append({'photo': path.name, 'tag': photo_tag(path.name),
                     'flight_dets': len(flight), 'flight_best': max((d[4] for d in flight), default=None),
                     'plain_dets': len(plain), 'plain_best': max((d[4] for d in plain), default=None)})
        if out_dir is not None:
            save_window(frame, flight, None, Path(out_dir) / 'photos' / f'{path.stem}.jpg')
    return rows


def save_window(win, dets, target, path):
    import cv2
    path.parent.mkdir(parents=True, exist_ok=True)
    img = win.copy()
    if target is not None:
        cv2.rectangle(img, (int(target[0]), int(target[1])), (int(target[2]), int(target[3])), (0, 0, 255), 1)
    for cx, cy, w, h, c in dets:
        cv2.rectangle(img, (int(cx - w / 2), int(cy - h / 2)), (int(cx + w / 2), int(cy + h / 2)), (0, 255, 0), 1)
        cv2.putText(img, f'{c:.2f}', (int(cx - w / 2), max(10, int(cy - h / 2) - 2)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.35, (0, 255, 0), 1)
    cv2.imwrite(str(path), img)


# ---------------------------------------------------------------- reports

def pct(k, n):
    return f'{k}/{n} ({100 * k / n:.0f} %)' if n else '0/0'


def conf_txt(v):
    return '-' if v is None else f'{v:.2f}'


def print_dataset_report(people, background, notes, angles):
    print(f'\nimages scored: {notes["images"]} (sizes: {notes["image_sizes"]}); without labels: '
          f'{notes["unlabelled_images"]}; people that could not be placed in a window: {notes["unplaceable"]}')
    if notes['missing_splits']:
        print(f'splits not found: {notes["missing_splits"]}')
    scaled = sum(r['scaled'] for r in people)
    print(f'people: {len(people)}, of whom {scaled} were scaled down to fit the {WIN_W} x {WIN_H} window')
    print(f'flight pipeline: {len(angles)} rotations {angles}; plain: one pass, no rotation\n')
    for title, key in (('All people', None), ('By pose class', 'pose'), ('By size (longer side, window px)', 'size')):
        rows = [dict(r, all='all') for r in people] if key is None else people
        groups = summarise(rows, key or 'all')
        order = [b[2] for b in SIZE_BUCKETS] if key == 'size' else sorted(groups)
        print(f'| {title} | People | Found, flight | Found, plain | Median conf of found (flight) |')
        print('|---|---|---|---|---|')
        for name in order:
            if name in groups:
                g = groups[name]
                print(f'| {name} | {g["people"]} | {pct(g["flight"], g["people"])} | {pct(g["plain"], g["people"])} | '
                      f'{conf_txt(g["flight_median_conf"])} |')
        print()
    pf = sum(r['flight_false'] for r in people)
    pp = sum(r['plain_false'] for r in people)
    print(f'false alarms in person windows: flight {pf}, plain {pp} over {len(people)} windows')
    bf = sum(r['flight_false'] for r in background)
    bp = sum(r['plain_false'] for r in background)
    bw = sum(1 for r in background if r['flight_false'])
    print(f'background windows: {len(background)}; with a flight false alarm: {bw}; '
          f'false alarms flight {bf}, plain {bp}')


def print_photo_report(rows):
    tags = sorted({r['tag'] for r in rows}, key=lambda t: (t == 'empty', t))
    print('| Tag | Photos | With a detection, flight | With a detection, plain | Best conf per photo (flight) |')
    print('|---|---|---|---|---|')
    for t in tags:
        rs = [r for r in rows if r['tag'] == t]
        best = ', '.join(conf_txt(r['flight_best']) for r in rs)
        print(f'| {t} | {len(rs)} | {pct(sum(r["flight_dets"] > 0 for r in rs), len(rs))} | '
              f'{pct(sum(r["plain_dets"] > 0 for r in rs), len(rs))} | {best} |')
    print('\nempty_ photos should have no detection; every other tag should have one person.')


def write_csv(path, rows):
    if not rows:
        return
    with open(path, 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split('\n\n')[0])
    ap.add_argument('root', nargs='?', help='dataset folder in YOLO layout (with data.yaml)')
    ap.add_argument('--photos', help='folder of your own photos (photos mode)')
    ap.add_argument('--splits', nargs='+', default=['test'], help='dataset splits to score (default: test)')
    ap.add_argument('--out', required=True, help='folder for the CSV files, the summary and saved windows')
    ap.add_argument('--weights', default='/workspace/yolov8n.pt')
    ap.add_argument('--params', default=str(PARAMS), help='pushpak_params.yaml (angles, imgsz, threshold)')
    ap.add_argument('--max-images', type=int, help='score at most this many images per split')
    ap.add_argument('--bg-per-image', type=int, default=1, help='background windows per image')
    ap.add_argument('--save-missed', type=int, default=60, help='save up to this many windows of missed people')
    ap.add_argument('--seed', type=int, default=0)
    args = ap.parse_args()
    if bool(args.root) == bool(args.photos):
        raise SystemExit('give a dataset folder or --photos DIR (one of the two)')

    angles, imgsz, conf = flight_settings(args.params)
    from ultralytics import YOLO
    model = YOLO(args.weights)
    os.makedirs(args.out, exist_ok=True)

    def detect(win):
        return flight_detect(model, win, angles, imgsz, conf), plain_detect(model, win, imgsz, conf)

    stamp = time.strftime('%Y-%m-%d_%H%M')
    settings = {'angles': angles, 'imgsz': imgsz, 'conf': conf, 'window': [WIN_W, WIN_H], 'fill': FILL,
                'merge_px': MERGE_PX, 'weights': args.weights, 'seed': args.seed}
    t0 = time.time()
    if args.photos:
        rows = evaluate_photos(args.photos, detect, out_dir=args.out)
        write_csv(os.path.join(args.out, f'm9_photos_{stamp}.csv'), rows)
        print_photo_report(rows)
        summary = {'mode': 'photos', 'folder': args.photos, 'settings': settings, 'photos': rows}
    else:
        rng = np.random.default_rng(args.seed)
        people, background, notes = evaluate_dataset(model, args.root, args.splits, detect, rng,
                                                      args.max_images, args.bg_per_image,
                                                      args.save_missed, args.out)
        write_csv(os.path.join(args.out, f'm9_people_{stamp}.csv'), people)
        write_csv(os.path.join(args.out, f'm9_background_{stamp}.csv'), background)
        print_dataset_report(people, background, notes, angles)
        summary = {'mode': 'dataset', 'root': args.root, 'splits': args.splits, 'settings': settings,
                   'notes': notes, 'all': summarise([dict(r, all='all') for r in people], 'all'),
                   'by_pose': summarise(people, 'pose'), 'by_size': summarise(people, 'size'),
                   'false_alarms': {'person_windows': len(people),
                                    'flight': sum(r['flight_false'] for r in people),
                                    'plain': sum(r['plain_false'] for r in people),
                                    'background_windows': len(background),
                                    'background_flight': sum(r['flight_false'] for r in background),
                                    'background_plain': sum(r['plain_false'] for r in background)}}
    summary['seconds'] = round(time.time() - t0, 1)
    with open(os.path.join(args.out, f'm9_summary_{stamp}.json'), 'w') as f:
        json.dump(summary, f, indent=1, default=str)
    print(f'\n{summary["seconds"]} s; results in {args.out} (m9_*_{stamp}.csv, m9_summary_{stamp}.json)')


if __name__ == '__main__':
    main()
