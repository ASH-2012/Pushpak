# tools/aihub_accuracy.py
"""Measurement 11: does the INT8 detector find the same people as the float one on the QCS6490?

Both batch-12 models compiled for E26 (float compile j569m7j65, INT8 compile jp2qdr8rp) run on the
same frames on the real device (Dragonwing RB3 Gen 2, QCS6490) through AI Hub inference jobs. The
frames come from tools/aihub_accuracy_frames.py: flight frames where the drone published a survivor,
plus frames with nobody in view, each as the 12 rotations perception sends in one batch.

The raw outputs (12, 84, 3549) are decoded the way the flight code does it: Ultralytics' rule
(keep a box when its best class is person and that score is at least 0.40), NMS at IoU 0.7, boxes
scaled from 416 back to the rotated square, mapped back through the inverse rotation, dropped if
their centre leaves the frame, then merged across rotations (centres closer than 30 px, highest
confidence kept). The float model is the reference; for each frame the INT8 detections are matched
to the float ones by centre distance (at most 30 px, the flight's own merge distance).

Reported, for float and INT8: detections, frames with at least one person, matched / missed /
extra against float, median confidence change and centre shift; and both against the flight's own
published detections (PyTorch on the laptop GPU) on the same frames.

A model compiled with split outputs (tools/aihub_profile.py --split-outputs) returns boxes and
scores separately; they are joined back into the (12, 84, A) layout before decoding.

--quant-name labels the quantized model in files and tables (default int8): the 16-bit-activation
model of measurement 11b is scored with --quant-name w8a16 and its compile job in --quant-compile.
For each model the confidence spread is printed too (lowest, median, highest, distinct values),
because the first split INT8 model gave every person exactly 0.50 (E30).

Runs on the HELIOS host in the AI Hub venv; the outputs are saved, so --reuse re-scores without new jobs:
  ~/.venvs/aihub/bin/python tools/aihub_accuracy.py --frames bags/aihub/m11_frames.npz --out bags/aihub/m11
  ~/.venvs/aihub/bin/python tools/aihub_accuracy.py --frames bags/aihub/m11_frames.npz --out bags/aihub/m11b \\
      --int8-compile <compile job of the split INT8 model> --float-outputs bags/aihub/m11/m11_outputs_float.npy
  ~/.venvs/aihub/bin/python tools/aihub_accuracy.py --frames bags/aihub/m11_frames.npz --out bags/aihub/m11c \\
      --quant-name w8a16 --quant-compile <compile job of w8a16_b12_qnn> --float-outputs bags/aihub/m11/m11_outputs_float.npy
"""

import argparse
import csv
import json
import math
import os
import re
import sys
import time

import numpy as np

FLOAT_COMPILE_JOB = 'j569m7j65'
INT8_COMPILE_JOB = 'jp2qdr8rp'
CONF = 0.40
NMS_IOU = 0.7
MERGE_PX = 30.0
MATCH_PX = 30.0
SIZE = 416


# ---------------------------------------------------------------- decoding (numpy only)

def nms(xyxy, scores, iou):
    """Indices kept by greedy NMS, highest score first."""
    order = np.argsort(-scores, kind='stable')
    keep = []
    while order.size:
        i = order[0]
        keep.append(int(i))
        if order.size == 1:
            break
        rest = order[1:]
        x1 = np.maximum(xyxy[i, 0], xyxy[rest, 0])
        y1 = np.maximum(xyxy[i, 1], xyxy[rest, 1])
        x2 = np.minimum(xyxy[i, 2], xyxy[rest, 2])
        y2 = np.minimum(xyxy[i, 3], xyxy[rest, 3])
        inter = np.clip(x2 - x1, 0, None) * np.clip(y2 - y1, 0, None)
        area = lambda b: (b[..., 2] - b[..., 0]) * (b[..., 3] - b[..., 1])  # noqa: E731
        union = area(xyxy[i]) + area(xyxy[rest]) - inter
        order = rest[inter / np.maximum(union, 1e-12) <= iou]
    return keep


def decode_rotation(out, conf=CONF, iou=NMS_IOU, max_det=300):
    """One rotation's raw output (84, A) -> person boxes (K, 4) xyxy in model-input pixels and scores (K,)."""
    boxes, cls = out[:4].T, out[4:]
    best = cls.argmax(axis=0)
    score = cls.max(axis=0)
    keep = (score >= conf) & (best == 0)
    if not keep.any():
        return np.zeros((0, 4)), np.zeros(0)
    b, s = boxes[keep], score[keep]
    xyxy = np.stack([b[:, 0] - b[:, 2] / 2, b[:, 1] - b[:, 3] / 2, b[:, 0] + b[:, 2] / 2, b[:, 1] + b[:, 3] / 2], 1)
    k = nms(xyxy, s, iou)[:max_det]
    return xyxy[k], s[k]


def invert_affine(M):
    A, t = M[:, :2], M[:, 2]
    Ai = np.linalg.inv(A)
    return np.hstack([Ai, (-Ai @ t)[:, None]])


def to_original(xyxy_sq, M, ox, oy):
    """Axis-aligned box in the original frame from a box in the rotated square (as TTARotation does it)."""
    Mi = invert_affine(M)
    x1, y1, x2, y2 = xyxy_sq
    pts = np.array([[x1, y1], [x2, y1], [x2, y2], [x1, y2]], float)
    mapped = pts @ Mi[:, :2].T + Mi[:, 2] - np.array([ox, oy], float)
    lo, hi = mapped.min(0), mapped.max(0)
    return ((lo + hi) / 2).tolist() + (hi - lo).tolist()  # cx, cy, w, h


def merge(dets, dist=MERGE_PX):
    """dets: [(cx, cy, w, h, conf)] -> kept, highest confidence first, as TTARotation.merge_detections."""
    kept = []
    for d in sorted(dets, key=lambda d: d[4], reverse=True):
        if all(math.hypot(d[0] - k[0], d[1] - k[1]) >= dist for k in kept):
            kept.append(d)
    return kept


def decode_frame(out12, rot_mats, square, frame_hw, size=SIZE, conf=CONF):
    """Raw (12, 84, A) output of one frame -> merged detections [(cx, cy, w, h, conf)] in frame pixels."""
    s, ox, oy = (int(v) for v in square)
    h, w = (int(v) for v in frame_hw)
    gain = size / s
    cands = []
    for out, M in zip(out12, rot_mats):
        xyxy, sc = decode_rotation(np.asarray(out, np.float64), conf)
        for box, c in zip(xyxy, sc):
            sq = np.clip(box / gain, 0, s)
            cx, cy, bw, bh = to_original(sq, M, ox, oy)
            if 0.0 <= cx < w and 0.0 <= cy < h:
                cands.append((cx, cy, bw, bh, float(c)))
    return merge(cands)


# ---------------------------------------------------------------- comparison

def match(ref, test, dist=MATCH_PX):
    """Greedy one-to-one match by centre distance, closest pairs first: (pairs, missed_ref, extra_test)."""
    pairs_all = sorted((math.hypot(r[0] - t[0], r[1] - t[1]), i, j)
                       for i, r in enumerate(ref) for j, t in enumerate(test))
    used_r, used_t, pairs = set(), set(), []
    for d, i, j in pairs_all:
        if d <= dist and i not in used_r and j not in used_t:
            used_r.add(i)
            used_t.add(j)
            pairs.append((i, j, d))
    return pairs, [i for i in range(len(ref)) if i not in used_r], [j for j in range(len(test)) if j not in used_t]


def compare(ref_frames, test_frames, kinds):
    """Per-kind counts of test against ref; frames are lists of detections [(cx, cy, w, h, conf)]."""
    out = {}
    for kind in sorted(set(kinds)):
        idx = [i for i, k in enumerate(kinds) if k == kind]
        n_ref = sum(len(ref_frames[i]) for i in idx)
        n_test = sum(len(test_frames[i]) for i in idx)
        matched = missed = extra = 0
        dconf, shift = [], []
        for i in idx:
            pairs, miss, ext = match(ref_frames[i], test_frames[i])
            matched += len(pairs)
            missed += len(miss)
            extra += len(ext)
            for a, b, d in pairs:
                dconf.append(test_frames[i][b][4] - ref_frames[i][a][4])
                shift.append(d)
        out[kind] = {
            'frames': len(idx),
            'ref_detections': n_ref, 'test_detections': n_test,
            'ref_frames_with_person': sum(1 for i in idx if ref_frames[i]),
            'test_frames_with_person': sum(1 for i in idx if test_frames[i]),
            'matched': matched, 'missed': missed, 'extra': extra,
            'median_conf_change': float(np.median(dconf)) if dconf else None,
            'median_centre_shift_px': float(np.median(shift)) if shift else None,
        }
    return out


def score_stats(frames):
    """Confidence spread over every detection in frames (lists of (cx, cy, w, h, conf))."""
    conf = sorted(float(d[4]) for f in frames for d in f)
    if not conf:
        return {'detections': 0, 'lowest': None, 'median': None, 'highest': None, 'distinct': 0}
    return {'detections': len(conf), 'lowest': conf[0], 'median': float(np.median(conf)),
            'highest': conf[-1], 'distinct': len({round(c, 3) for c in conf})}


def jobs_file(out_dir, quant):
    """m11_jobs.json for the int8 run (as before), m11_jobs_<name>.json for any other quantized model."""
    return os.path.join(out_dir, 'm11_jobs.json' if quant == 'int8' else f'm11_jobs_{quant}.json')


def load_outputs(path, n):
    """Saved raw outputs as (n, 12, 84, A); accepts (n, 12, A, 84) too."""
    raw = np.load(path)
    if raw.ndim == 4 and raw.shape[:2] == (n, 12) and raw.shape[2] != 84 and raw.shape[3] == 84:
        raw = raw.transpose(0, 1, 3, 2)
    if raw.ndim != 4 or raw.shape[:3] != (n, 12, 84):
        raise SystemExit(f'{path}: shape {raw.shape}; expected ({n}, 12, 84, A)')
    return raw


def flight_frames(data, n):
    frames = [[] for _ in range(n)]
    for f, (x1, y1, x2, y2), c in zip(data['flight_frame'], data['flight_xyxy'], data['flight_conf']):
        frames[int(f)].append(((x1 + x2) / 2, (y1 + y2) / 2, x2 - x1, y2 - y1, float(c)))
    return frames


# ---------------------------------------------------------------- AI Hub

def join_outputs(outs):
    """AI Hub output dict -> list of (12, C, A) arrays: the single output, or boxes and scores joined
    (the 4-channel output first, as in the exported model)."""
    names = list(outs)
    if len(names) == 1:
        return [np.asarray(o, np.float32) for o in outs[names[0]]]
    if len(names) != 2:
        raise SystemExit(f'expected one or two outputs, got {names}')
    first = [np.asarray(o, np.float32) for o in outs[names[0]]]
    second = [np.asarray(o, np.float32) for o in outs[names[1]]]
    if first[0].shape[1] != 4:
        first, second = second, first
    if first[0].shape[1] != 4:
        raise SystemExit(f'neither output has 4 box channels: {names}')
    return [np.concatenate([a, b], axis=1) for a, b in zip(first, second)]


def input_shape(target_shapes, name):
    """The input shape a compiled model expects, from a compile job's target_shapes, or None."""
    entry = (target_shapes or {}).get(name)
    if entry is None:
        return None
    shape = entry[0] if isinstance(entry, (tuple, list)) and entry and isinstance(entry[0], (tuple, list)) else entry
    return tuple(int(v) for v in shape)


def model_inputs(images, shape):
    """uint8 (N, 12, H, W, 3) -> list of float32 batches in 0..1, channels first unless the model wants last."""
    channels_last = shape is not None and shape[-1] == 3
    out = []
    for i in range(images.shape[0]):
        b = images[i] if channels_last else images[i].transpose(0, 3, 1, 2)
        out.append(np.ascontiguousarray(b, dtype=np.float32) / 255.0)
    if shape is not None and out[0].shape != shape:
        raise SystemExit(f'model expects {shape}, frames give {out[0].shape}')
    return out


def run_jobs(data, out_dir, compile_jobs, quant='int8'):
    import qai_hub as hub
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    from aihub_profile import DEVICE, INPUT_NAME, job_ref, wait_ok

    cjobs = {tag: hub.get_job(cid) for tag, cid in compile_jobs.items()}
    shapes = {}
    for tag, cjob in cjobs.items():
        getter = getattr(cjob, 'get_target_shapes', None)
        shapes[tag] = input_shape(getter() if callable(getter) else getattr(cjob, 'target_shapes', None), INPUT_NAME)
        print(f'{tag}: compile job {job_ref(cjob)}; input {INPUT_NAME} {shapes[tag]}')
    if len(set(shapes.values())) != 1:
        raise SystemExit(f'the models expect different inputs: {shapes}')
    inputs = model_inputs(data['images'], next(iter(shapes.values())))
    print(f'{len(inputs)} inputs of shape {inputs[0].shape}; uploading once for both jobs')
    dataset = hub.upload_dataset({INPUT_NAME: inputs}, name='pushpak-m11-frames')
    device = hub.Device(DEVICE)
    jobs = {}
    for tag, cjob in cjobs.items():
        job = hub.submit_inference_job(model=cjob.get_target_model(), device=device, inputs=dataset,
                                       name=f'pushpak-m11-{tag}-b12')
        print(f'{tag}: inference job {job_ref(job)}')
        jobs[tag] = job
    for tag, job in jobs.items():
        wait_ok(job, f'{tag} inference')
        outs = job.download_output_data()
        arr = np.stack(join_outputs(outs))
        np.save(os.path.join(out_dir, f'm11_outputs_{tag}.npy'), arr)
        print(f'{tag}: outputs {list(outs)} -> {arr.shape} saved')
    with open(jobs_file(out_dir, quant), 'w') as f:
        json.dump({'compile': compile_jobs, 'inference': {tag: job.job_id for tag, job in jobs.items()}}, f, indent=1)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split('\n\n')[0])
    ap.add_argument('--frames', required=True, help='npz from tools/aihub_accuracy_frames.py')
    ap.add_argument('--out', required=True, help='folder for the raw outputs and the summary')
    ap.add_argument('--reuse', action='store_true', help='score the saved outputs; submit no jobs')
    ap.add_argument('--float-compile', default=FLOAT_COMPILE_JOB)
    ap.add_argument('--quant-compile', '--int8-compile', dest='quant_compile', default=INT8_COMPILE_JOB,
                    help='compile job of the quantized model (--int8-compile is the older name)')
    ap.add_argument('--quant-name', default='int8', help='label of the quantized model in files and tables')
    ap.add_argument('--float-outputs', help='saved float outputs (.npy) of the same frames: no float job')
    args = ap.parse_args()
    q = args.quant_name
    if not re.fullmatch(r'[a-z0-9_]+', q) or q == 'float':
        raise SystemExit('--quant-name: lower-case letters, digits and _ only, and not "float"')

    data = np.load(args.frames)
    os.makedirs(args.out, exist_ok=True)
    if args.float_outputs:
        import shutil
        shutil.copyfile(args.float_outputs, os.path.join(args.out, 'm11_outputs_float.npy'))
    if not args.reuse:
        jobs = {q: args.quant_compile} if args.float_outputs else {
            'float': args.float_compile, q: args.quant_compile}
        run_jobs(data, args.out, jobs, q)

    kinds = [str(k) for k in data['kind']]
    n = len(kinds)
    decoded = {}
    for tag in ('float', q):
        raw = load_outputs(os.path.join(args.out, f'm11_outputs_{tag}.npy'), n)
        decoded[tag] = [decode_frame(raw[i], data['rot_mats'], data['square'], data['frame_hw']) for i in range(n)]
    flight = flight_frames(data, n)

    summary = {
        'frames': args.frames,
        'quantized_model': q,
        'jobs': json.load(open(jobs_file(args.out, q))) if os.path.exists(jobs_file(args.out, q)) else None,
        'settings': {'conf': CONF, 'nms_iou': NMS_IOU, 'merge_px': MERGE_PX, 'match_px': MATCH_PX},
        f'{q}_vs_float': compare(decoded['float'], decoded[q], kinds),
        'float_vs_flight': compare(flight, decoded['float'], kinds),
        f'{q}_vs_flight': compare(flight, decoded[q], kinds),
        'confidence': {'flight': score_stats(flight), 'float': score_stats(decoded['float']),
                       q: score_stats(decoded[q])},
    }
    stamp = time.strftime('%Y-%m-%d_%H%M')
    with open(os.path.join(args.out, f'm11_summary_{stamp}.json'), 'w') as f:
        json.dump(summary, f, indent=1)
    with open(os.path.join(args.out, f'm11_frames_{stamp}.csv'), 'w', newline='') as f:
        w = csv.writer(f)
        w.writerow(['frame', 'kind', 'header_stamp_ns', 'flight', 'float', q, 'float_best_conf', f'{q}_best_conf'])
        for i in range(n):
            best = lambda d: max((x[4] for x in d), default='')  # noqa: E731
            w.writerow([i, kinds[i], int(data['header_stamp_ns'][i]), len(flight[i]), len(decoded['float'][i]),
                        len(decoded[q][i]), best(decoded['float'][i]), best(decoded[q][i])])

    print('\n| Comparison | Frames | Reference dets | Tested dets | Frames with a person (ref / tested) | '
          'Matched | Missed | Extra | Median conf change | Median shift px |')
    print('|---|---|---|---|---|---|---|---|---|---|')
    for name in (f'{q}_vs_float', 'float_vs_flight', f'{q}_vs_flight'):
        for kind, r in summary[name].items():
            fmt = lambda v, p: '-' if v is None else f'{v:+.3f}' if p == 'c' else f'{v:.1f}'  # noqa: E731
            print(f'| {name} ({kind}) | {r["frames"]} | {r["ref_detections"]} | {r["test_detections"]} | '
                  f'{r["ref_frames_with_person"]} / {r["test_frames_with_person"]} | {r["matched"]} | {r["missed"]} | '
                  f'{r["extra"]} | {fmt(r["median_conf_change"], "c")} | {fmt(r["median_centre_shift_px"], "p")} |')
    print('\n| Model | Detections | Lowest conf | Median | Highest | Distinct values |')
    print('|---|---|---|---|---|---|')
    for name, c in summary['confidence'].items():
        f3 = lambda v: '-' if v is None else f'{v:.3f}'  # noqa: E731
        print(f'| {name} | {c["detections"]} | {f3(c["lowest"])} | {f3(c["median"])} | {f3(c["highest"])} | '
              f'{c["distinct"]} |')
    print(f'\nsummary written to {args.out}/m11_summary_{stamp}.json and m11_frames_{stamp}.csv')


if __name__ == '__main__':
    main()
