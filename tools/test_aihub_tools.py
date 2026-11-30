# tools/test_aihub_tools.py
"""Tests for the Qualcomm AI Hub helpers that need neither qai-hub nor ROS:
tools/aihub_summary.py (the numbers quoted as E26) and the frame helpers in tools/aihub_calib_frames.py.
"""

import csv
import importlib.util
import json
import sys
import types
from pathlib import Path

import numpy as np
import pytest

TOOLS = Path(__file__).resolve().parent


def load(name):
    spec = importlib.util.spec_from_file_location(name, TOOLS / f'{name}.py')
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


summary = load('aihub_summary')
calib = load('aihub_calib_frames')


def fake_profile(times_us, units, mem=12_000_000):
    return {'execution_summary': {'all_inference_times': times_us,
                                  'estimated_inference_time': min(times_us),
                                  'estimated_inference_peak_memory': mem},
            'execution_detail': [{'compute_unit': u} for u in units]}


# ---------------------------------------------------------------- aihub_summary

def test_quotes_the_median_not_ai_hubs_minimum():
    s = summary.summarise(fake_profile([3920, 5520, 5600, 6630, 5400], ['NPU'] * 279), batch=1)
    assert s['runs'] == 5
    assert s['median_ms'] == pytest.approx(5.52)
    assert s['min_ms'] == pytest.approx(3.92) and s['aihub_estimated_ms'] == pytest.approx(3.92)
    assert s['max_ms'] == pytest.approx(6.63)
    assert s['compute_units'] == {'NPU': 279}
    assert s['aihub_peak_memory_mb'] == pytest.approx(12.0)


def test_per_image_time_for_the_12_rotation_batch():
    s = summary.summarise(fake_profile([59360, 59360, 59360], ['NPU']), batch=12)
    assert s['median_per_image_ms'] == pytest.approx(59.36 / 12)


def test_batch_from_config_name():
    assert summary.batch_of('int8_b12') == 12
    assert summary.batch_of('float_b1') == 1


def test_profile_without_runs_gives_no_numbers():
    s = summary.summarise({'execution_summary': {}}, batch=1)
    assert s['runs'] == 0 and s['median_ms'] is None


def test_table_and_csv_carry_job_ids(tmp_path, capsys, monkeypatch):
    times = {'float_b1': [45440, 54910, 59950], 'float_b12': [189080, 190970, 214190],
             'int8_b1': [3920, 5520, 6630], 'int8_b12': [48410, 59360, 61980]}
    for config, t in times.items():
        (tmp_path / f'profile_{config}.json').write_text(json.dumps(fake_profile(t, ['NPU'] * 3)))
    jobs = tmp_path / 'run.csv'
    with open(jobs, 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=['config', 'quantize_job', 'compile_job', 'profile_job'])
        w.writeheader()
        w.writerow({'config': 'int8_b12', 'quantize_job': 'jq1', 'compile_job': 'jc1', 'profile_job': 'jp1'})
    out = tmp_path / 'summary.csv'
    monkeypatch.setattr(sys, 'argv', ['aihub_summary', str(tmp_path), '--jobs', str(jobs), '--csv', str(out)])
    summary.main()
    printed = capsys.readouterr().out
    assert '| int8_b12 | 59.4 (48.4-62.0), 3 | 4.95 |' in printed
    assert 'jq1 / jc1 / jp1' in printed
    rows = {r['config']: r for r in csv.DictReader(open(out))}
    assert set(rows) == set(summary.CONFIGS)
    assert float(rows['int8_b1']['median_ms']) == pytest.approx(5.52)


# ---------------------------------------------------------------- aihub_calib_frames

def image_msg(encoding, img):
    h, w = img.shape[:2]
    ch = 1 if img.ndim == 2 else img.shape[2]
    step = w * ch + 8  # padded rows, as real images can have
    buf = np.zeros((h, step), np.uint8)
    buf[:, :w * ch] = img.reshape(h, w * ch)
    return types.SimpleNamespace(encoding=encoding, height=h, width=w, step=step, data=buf.tobytes())


def test_to_rgb_handles_every_camera_encoding():
    rgb = np.zeros((24, 32, 3), np.uint8)
    rgb[..., 0], rgb[..., 1], rgb[..., 2] = 200, 50, 10
    assert (calib.to_rgb(image_msg('rgb8', rgb)) == rgb).all()
    assert (calib.to_rgb(image_msg('bgr8', rgb[:, :, ::-1].copy())) == rgb).all()
    rgba = np.concatenate([rgb, np.full((24, 32, 1), 255, np.uint8)], axis=2)
    assert (calib.to_rgb(image_msg('rgba8', rgba)) == rgb).all()
    assert calib.to_rgb(image_msg('mono8', rgb[:, :, 0].copy())).shape == (24, 32, 3)
    with pytest.raises(SystemExit):
        calib.to_rgb(image_msg('32FC1', rgb[:, :, 0].copy()))


def test_pick_spreads_frames_and_skips_the_ends():
    idx = calib.pick(6925, 12)
    assert len(idx) == 12 and idx == sorted(idx)
    assert idx[0] >= int(6925 * 0.05) and idx[-1] <= int(6925 * 0.95)
    with pytest.raises(SystemExit):
        calib.pick(5, 12)


def test_letterbox_matches_the_detector_input():
    pytest.importorskip('cv2')
    frame = np.full((240, 320, 3), 200, np.uint8)
    out = calib.letterbox(frame, 416)
    assert out.shape == (416, 416, 3)
    assert out[0, 0, 0] == 114 and out[208, 208, 0] == 200  # grey bars top and bottom, image in the middle
