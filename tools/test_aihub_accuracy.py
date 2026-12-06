# tools/test_aihub_accuracy.py
"""Tests for measurement 11: decoding the device outputs the way the flight code does, and scoring."""

import math
import os
import sys

import numpy as np
import pytest

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(os.path.dirname(HERE), 'src', 'navigation_brain'))

import aihub_accuracy as acc  # noqa: E402
import aihub_accuracy_frames as frames  # noqa: E402

A = 50  # anchors in the synthetic outputs


def raw_with(boxes):
    """(84, A) output with the given (cx, cy, w, h, class, score) boxes in the first columns."""
    out = np.zeros((84, A))
    for k, (cx, cy, w, h, cls, score) in enumerate(boxes):
        out[:4, k] = (cx, cy, w, h)
        out[4 + cls, k] = score
    return out


def test_decode_keeps_person_boxes_only_when_person_is_the_best_class():
    out = raw_with([(100, 100, 40, 80, 0, 0.9),     # person
                    (300, 300, 40, 80, 0, 0.3),     # below 0.40
                    (200, 200, 40, 80, 5, 0.95)])   # bus wins
    out[4, 2] = 0.6                                 # person is not the best class of box 2
    xyxy, sc = acc.decode_rotation(out)
    assert sc.tolist() == [0.9]
    assert np.allclose(xyxy[0], [80, 60, 120, 140])


def test_nms_removes_the_overlapping_lower_box():
    out = raw_with([(100, 100, 40, 80, 0, 0.9), (102, 101, 40, 80, 0, 0.8), (300, 100, 40, 80, 0, 0.7)])
    _, sc = acc.decode_rotation(out)
    assert sc.tolist() == [0.9, 0.7]


def test_to_original_matches_the_flight_code():
    pc = pytest.importorskip('navigation_brain.perception_core')
    T = pc.TTARotation
    s, ox, oy = T.compute_square_padding(320, 240)
    for angle in (0, 30, 90, 210, 330):
        M = T.rotate_image(np.zeros((s, s, 3), np.uint8), angle, s)[1]
        box = (120.0, 140.0, 190.0, 260.0)
        want = T.map_rotated_bbox_to_original(*box, M, ox, oy)
        assert np.allclose(acc.to_original(np.array(box), M, ox, oy), want)


def test_decode_frame_merges_one_person_seen_in_two_rotations():
    pc = pytest.importorskip('navigation_brain.perception_core')
    T = pc.TTARotation
    h, w = 240, 320
    s, ox, oy = T.compute_square_padding(w, h)
    angles = [0, 30, 60, 90, 120, 150, 180, 210, 240, 270, 300, 330]
    mats = np.stack([T.rotate_image(np.zeros((s, s, 3), np.uint8), a, s)[1] for a in angles])
    gain = acc.SIZE / s
    person = (160.0, 120.0)
    out12 = np.zeros((12, 84, A))
    for r, score in ((0, 0.9), (3, 0.8)):
        x, y = person[0] + ox, person[1] + oy
        rx, ry = mats[r] @ np.array([x, y, 1.0])
        out12[r] = raw_with([(rx * gain, ry * gain, 40 * gain, 40 * gain, 0, score)])
    dets = acc.decode_frame(out12, mats, (s, ox, oy), (h, w))
    assert len(dets) == 1
    cx, cy, _, _, conf = dets[0]
    assert math.hypot(cx - person[0], cy - person[1]) < 1.0 and conf == 0.9


def test_merge_keeps_far_apart_detections():
    kept = acc.merge([(10, 10, 5, 5, 0.5), (12, 12, 5, 5, 0.9), (100, 100, 5, 5, 0.6)])
    assert [k[4] for k in kept] == [0.9, 0.6]


def test_match_and_compare():
    ref = [[(10, 10, 5, 5, 0.9), (200, 200, 5, 5, 0.8)], [], [(50, 50, 5, 5, 0.7)]]
    test = [[(12, 10, 5, 5, 0.85)], [(5, 5, 5, 5, 0.5)], [(52, 50, 5, 5, 0.6)]]
    pairs, missed, extra = acc.match(ref[0], test[0])
    assert [(p[0], p[1]) for p in pairs] == [(0, 0)] and missed == [1] and extra == []
    c = acc.compare(ref, test, ['det', 'empty', 'det'])
    assert c['det']['matched'] == 2 and c['det']['missed'] == 1 and c['det']['extra'] == 0
    assert c['det']['ref_frames_with_person'] == 2 and c['det']['test_frames_with_person'] == 2
    assert c['empty']['extra'] == 1 and c['empty']['median_conf_change'] is None
    assert math.isclose(c['det']['median_conf_change'], -0.075)


def test_model_inputs_follow_the_compiled_layout():
    images = np.full((2, 12, 416, 416, 3), 255, np.uint8)
    first = acc.model_inputs(images, None)
    assert first[0].shape == (12, 3, 416, 416) and first[0].dtype == np.float32 and first[0].max() == 1.0
    assert acc.model_inputs(images, (12, 416, 416, 3))[0].shape == (12, 416, 416, 3)
    with pytest.raises(SystemExit):
        acc.model_inputs(images, (1, 3, 416, 416))


def test_input_shape_reads_both_formats():
    assert acc.input_shape({'images': ((12, 3, 416, 416), 'float32')}, 'images') == (12, 3, 416, 416)
    assert acc.input_shape({'images': (12, 3, 416, 416)}, 'images') == (12, 3, 416, 416)
    assert acc.input_shape(None, 'images') is None


def test_load_outputs_accepts_anchors_first(tmp_path):
    p = tmp_path / 'o.npy'
    np.save(p, np.zeros((2, 12, A, 84), np.float32))
    assert acc.load_outputs(str(p), 2).shape == (2, 12, 84, A)
    np.save(p, np.zeros((2, 11, 84, A), np.float32))
    with pytest.raises(SystemExit):
        acc.load_outputs(str(p), 2)


def test_choose_skips_calibration_frames_and_keeps_empty_frames_away_from_detections():
    sec = 1_000_000_000
    image_stamps = [i * sec // 10 for i in range(200)]           # 20 s at 10 Hz
    image_bag = [s + 5 * sec for s in image_stamps]               # bag clock offset
    det_stamps = [image_stamps[i] for i in (20, 21, 60, 150)]
    calib_bag = [image_bag[60]]                                   # frame 60 was a calibration frame
    det_idx, empty_idx = frames.choose(image_stamps, image_bag, det_stamps, calib_bag, 12, 4)
    assert det_idx == [20, 21, 150]
    for i in empty_idx:
        assert min(abs(image_stamps[i] - d) for d in det_stamps) > 2 * sec
        assert abs(image_bag[i] - calib_bag[0]) >= 0.5 * sec
    assert len(empty_idx) == 4


def test_spread_takes_evenly_spaced_items():
    assert frames.spread(list(range(10)), 3) == [0, 4, 9]
    assert frames.spread([1, 2], 5) == [1, 2]


def test_frames_use_the_twelve_angles_the_flight_flies():
    pytest.importorskip('yaml')
    angles = frames.flight_angles()
    assert angles == [0, 30, 60, 90, 120, 150, 180, 210, 240, 270, 300, 330]


def test_join_outputs_puts_the_boxes_first_whatever_the_order():
    boxes = [np.full((12, 4, A), 1.0), np.full((12, 4, A), 2.0)]
    scores = [np.full((12, 80, A), 0.5), np.full((12, 80, A), 0.25)]
    for outs in ({'scores': scores, 'boxes': boxes}, {'boxes': boxes, 'scores': scores}):
        joined = acc.join_outputs(outs)
        assert len(joined) == 2 and joined[0].shape == (12, 84, A)
        assert joined[1][0, 0, 0] == 2.0 and joined[1][0, 4, 0] == 0.25
    single = acc.join_outputs({'output_0': [np.zeros((12, 84, A))]})
    assert single[0].shape == (12, 84, A)
    with pytest.raises(SystemExit):
        acc.join_outputs({'a': scores, 'b': scores})


def test_score_stats_shows_a_capped_model():
    capped = [[(10, 10, 5, 5, 0.5), (40, 40, 5, 5, 0.5)], [], [(20, 20, 5, 5, 0.5)]]
    s = acc.score_stats(capped)
    assert s == {'detections': 3, 'lowest': 0.5, 'median': 0.5, 'highest': 0.5, 'distinct': 1}
    spread = acc.score_stats([[(1, 1, 1, 1, 0.61)], [(2, 2, 1, 1, 0.91), (3, 3, 1, 1, 0.75)]])
    assert spread['distinct'] == 3 and spread['highest'] == 0.91
    assert acc.score_stats([[], []])['detections'] == 0


def test_jobs_file_keeps_the_old_name_for_int8():
    assert acc.jobs_file('out', 'int8') == os.path.join('out', 'm11_jobs.json')
    assert acc.jobs_file('out', 'w8a16') == os.path.join('out', 'm11_jobs_w8a16.json')
