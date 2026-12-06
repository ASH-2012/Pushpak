# tools/test_eval_real_images.py
"""Tests for tools/eval_real_images.py (measurement 9), with a stand-in detector instead of YOLO.

The stand-in "sees" a person wherever the image is bright: it returns the bounding box of every
pixel above 200. That is enough to check the flight pipeline's rotations and inverse mapping, the
windows, the scoring and both modes end to end without the model.
"""

import math
import os
import sys

import numpy as np
import pytest

cv2 = pytest.importorskip('cv2')

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import eval_real_images as ev  # noqa: E402

ANGLES = list(range(0, 360, 30))


class Boxes:
    def __init__(self, rows):
        a = np.array(rows, dtype=float).reshape(-1, 6)
        self.xyxy, self.conf, self.cls = a[:, :4], a[:, 4], a[:, 5]


class Result:
    def __init__(self, rows):
        self.boxes = Boxes(rows)


class BrightBlobModel:
    """predict() returns one person box around the bright pixels of each image, if any."""

    def __init__(self, conf=0.9):
        self.conf = conf
        self.calls = 0

    def predict(self, source, **kw):
        self.calls += 1
        imgs = source if isinstance(source, list) else [source]
        out = []
        for img in imgs:
            ys, xs = np.nonzero(img.max(axis=2) > 200)
            rows = [] if xs.size == 0 else [(xs.min(), ys.min(), xs.max() + 1, ys.max() + 1, self.conf, 0)]
            out.append(Result(rows))
        return out


def frame_with(rects, w=ev.WIN_W, h=ev.WIN_H, value=255):
    img = np.zeros((h, w, 3), dtype=np.uint8)
    for x1, y1, x2, y2 in rects:
        img[y1:y2, x1:x2] = value
    return img


def detect_with(model):
    return lambda win: (ev.flight_detect(model, win, ANGLES, 416, 0.4), ev.plain_detect(model, win, 416, 0.4))


def test_flight_settings_read_the_flown_values():
    angles, imgsz, conf = ev.flight_settings()
    assert angles == ANGLES and imgsz == 416 and conf == pytest.approx(0.4)


def test_flight_detect_maps_every_rotation_back_to_the_person():
    model = BrightBlobModel()
    dets = ev.flight_detect(model, frame_with([(100, 60, 140, 120)]), ANGLES, 416, 0.4)
    assert len(dets) == 1 and model.calls == 1           # one batched call, merged to one person
    cx, cy, _, _, conf = dets[0]
    assert abs(cx - 120) < 2 and abs(cy - 90) < 2 and conf == pytest.approx(0.9)


def test_flight_detect_drops_low_confidence_and_keeps_two_people_apart():
    assert ev.flight_detect(BrightBlobModel(conf=0.3), frame_with([(100, 60, 140, 120)]), ANGLES, 416, 0.4) == []
    dets = ev.plain_detect(BrightBlobModel(), frame_with([(10, 10, 30, 30)]), 416, 0.4)
    assert len(dets) == 1 and dets[0][:2] == (20.0, 20.0)


def test_result_boxes_keep_the_person_class_only():
    res = Result([(0, 0, 10, 10, 0.9, 0), (5, 5, 20, 20, 0.8, 2)])
    assert ev.result_boxes(res) == [(0.0, 0.0, 10.0, 10.0, 0.9)]
    assert ev.result_boxes(Result([])) == []


def test_person_window_holds_the_person_and_scales_big_ones():
    rng = np.random.default_rng(0)
    for _ in range(50):
        scale, x0, y0 = ev.person_window((500, 300, 520, 340), 1920, 1080, rng)
        b = ev.to_window((500, 300, 520, 340), scale, x0, y0)
        assert scale == 1.0 and b[0] >= 0 and b[1] >= 0 and b[2] <= ev.WIN_W and b[3] <= ev.WIN_H
    scale, x0, y0 = ev.person_window((100, 100, 700, 600), 1920, 1080, rng)
    b = ev.to_window((100, 100, 700, 600), scale, x0, y0)
    assert scale == pytest.approx(0.8 * 240 / 500)
    assert b[3] - b[1] == pytest.approx(0.8 * ev.WIN_H) and b[0] >= 0 and b[2] <= ev.WIN_W


def test_person_window_in_a_small_image_pads_instead_of_failing():
    rng = np.random.default_rng(1)
    scale, x0, y0 = ev.person_window((10, 10, 50, 80), 200, 150, rng)
    win = ev.cut(np.full((150, 200, 3), 9, np.uint8), scale, x0, y0)
    assert (x0, y0) == (0, 0) and win.shape == (ev.WIN_H, ev.WIN_W, 3) and win[200, 300].sum() == 0


def test_background_window_avoids_every_person():
    rng = np.random.default_rng(2)
    boxes = [(0, 0, 900, 1080), (1000, 0, 1920, 500)]
    for _ in range(20):
        x0, y0 = ev.background_window(boxes, 1920, 1080, rng)
        assert not any(ev.overlaps(b, (x0, y0, x0 + 320, y0 + 240)) for b in boxes)
    assert ev.background_window([(0, 0, 1920, 1080)], 1920, 1080, rng) is None


def test_score_window_counts_finds_bystanders_and_false_alarms():
    target, other = (10, 10, 50, 50), (100, 100, 140, 140)
    dets = [(30, 30, 5, 5, 0.7), (30, 31, 5, 5, 0.8), (120, 120, 5, 5, 0.9), (200, 200, 5, 5, 0.5)]
    assert ev.score_window(dets, target, [other]) == (True, 0.8, 1)
    assert ev.score_window([], target, []) == (False, None, 0)
    assert ev.score_window(dets, None, []) == (False, None, 4)


def test_read_labels_boxes_polygons_and_junk(tmp_path):
    p = tmp_path / 'a.txt'
    p.write_text('4 0.5 0.5 0.1 0.2\n1 0.1 0.1 0.3 0.1 0.3 0.4 0.1 0.4\nbad line\n2 0.5\n')
    got = ev.read_labels(p, 1000, 500)
    assert got[0] == (4, pytest.approx(450), pytest.approx(200), pytest.approx(550), pytest.approx(300))
    assert got[1] == (1, pytest.approx(100), pytest.approx(50), pytest.approx(300), pytest.approx(200))
    assert len(got) == 2


def test_dataset_layouts_and_class_names(tmp_path):
    (tmp_path / 'test' / 'images').mkdir(parents=True)
    (tmp_path / 'test' / 'labels').mkdir()
    (tmp_path / 'images' / 'valid').mkdir(parents=True)
    (tmp_path / 'labels' / 'valid').mkdir(parents=True)
    assert ev.split_dirs(tmp_path, 'test')[0].name == 'images'
    assert ev.split_dirs(tmp_path, 'valid')[0].parent.name == 'images'
    assert ev.split_dirs(tmp_path, 'train') is None
    (tmp_path / 'data.yaml').write_text("names: {0: Lying, 1: Stands}\n")
    assert ev.class_names(tmp_path) == ['Lying', 'Stands']
    (tmp_path / 'data.yaml').write_text("names: ['Laying down', 'Seated']\n")
    assert ev.class_names(tmp_path) == ['Laying down', 'Seated']


def test_size_buckets():
    assert ev.size_bucket((0, 0, 10, 20)) == '< 24 px'
    assert ev.size_bucket((0, 0, 50, 30)) == '48-96 px'
    assert ev.size_bucket((0, 0, 300, 30)) == '>= 96 px'


def make_dataset(root):
    """640 x 480 test images: one with a bright lying person and a bright standing one far apart,
    one with a dim person the stand-in cannot see, and one image without a label file."""
    (root / 'test' / 'images').mkdir(parents=True)
    (root / 'test' / 'labels').mkdir()
    (root / 'data.yaml').write_text("names: ['Lying', 'Standing']\n")
    img = np.zeros((480, 640, 3), np.uint8)
    img[100:130, 100:160] = 255          # lying, 60 x 30
    img[300:360, 500:520] = 255          # standing, 20 x 60
    cv2.imwrite(str(root / 'test' / 'images' / 'a.png'), img)
    (root / 'test' / 'labels' / 'a.txt').write_text(
        f'0 {130 / 640} {115 / 480} {60 / 640} {30 / 480}\n1 {510 / 640} {330 / 480} {20 / 640} {60 / 480}\n')
    dim = np.zeros((480, 640, 3), np.uint8)
    dim[200:240, 300:330] = 120
    cv2.imwrite(str(root / 'test' / 'images' / 'b.png'), dim)
    (root / 'test' / 'labels' / 'b.txt').write_text(f'0 {315 / 640} {220 / 480} {30 / 640} {40 / 480}\n')
    cv2.imwrite(str(root / 'test' / 'images' / 'c.png'), img)


def test_dataset_mode_end_to_end(tmp_path):
    make_dataset(tmp_path / 'ds')
    people, background, notes = ev.evaluate_dataset(
        None, tmp_path / 'ds', ['test', 'train'], detect_with(BrightBlobModel()), np.random.default_rng(0),
        save_missed=5, out_dir=tmp_path / 'out', log=lambda *_: None)
    assert notes['images'] == 2 and notes['unlabelled_images'] == 1 and notes['missing_splits'] == ['train']
    found = {(r['image'], r['pose']): (r['flight_found'], r['plain_found']) for r in people}
    assert found == {('a.png', 'Lying'): (True, True), ('a.png', 'Standing'): (True, True),
                     ('b.png', 'Lying'): (False, False)}
    assert sum(r['flight_false'] for r in people) == 0
    assert len(background) == 2 and sum(r['flight_false'] for r in background) == 0
    assert (tmp_path / 'out' / 'missed' / 'test_b_0.jpg').exists()
    groups = ev.summarise(people, 'pose')
    assert groups['Lying']['people'] == 2 and groups['Lying']['flight'] == 1
    assert groups['Standing']['flight_median_conf'] == pytest.approx(0.9)


def test_photos_mode_end_to_end(tmp_path):
    photos = tmp_path / 'photos'
    photos.mkdir()
    person = np.zeros((3000, 4000, 3), np.uint8)
    person[1000:2200, 1500:2100] = 255
    cv2.imwrite(str(photos / 'cover25_desk.jpg'), person)
    cv2.imwrite(str(photos / 'empty_desk.jpg'), np.zeros((3000, 4000, 3), np.uint8))
    rows = ev.evaluate_photos(photos, detect_with(BrightBlobModel()), out_dir=tmp_path / 'out')
    by_tag = {r['tag']: r for r in rows}
    assert by_tag['cover25']['flight_dets'] == 1 and by_tag['empty']['flight_dets'] == 0
    assert (tmp_path / 'out' / 'photos' / 'cover25_desk.jpg').exists()
    assert ev.photo_tag('IMG_001.JPG') == 'img' and ev.photo_tag('nounderscore.png') == 'untagged'
    assert ev.fit_to_frame(np.zeros((100, 400, 3), np.uint8)).shape == (ev.WIN_H, ev.WIN_W, 3)
