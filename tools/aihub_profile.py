# tools/aihub_profile.py
"""Profile the flight detector (YOLOv8n, 416 x 416) on a hosted Qualcomm device through Qualcomm AI Hub.

Four configurations, each compiled to LiteRT (TFLite) and profiled on the real device:
  float, batch 1    the model as exported
  float, batch 12   the flight setting: perception sends 12 rotations in one batched call
  int8,  batch 1    weights and activations quantized to INT8 (w8a8) by an AI Hub quantize job
  int8,  batch 12

Calibration frames come from tools/aihub_calib_frames.py (our own simulated camera). They only set
the INT8 ranges for this timing profile; INT8 accuracy is not measured here.

Before upload, each ONNX file is copied with graph inputs and outputs removed from value_info
(Ultralytics' export lists output0 there too, which the ONNX IR forbids and AI Hub rejects). The
copies are written next to the outputs as *_hub.onnx; nothing else in the model changes.

Every job is waited for and its status checked, so a failure stops that configuration with the
job's own error message and link, and the other configurations still run.

For each configuration it prints the job IDs and links, the inference time over the profiled runs
(median, min, max; AI Hub's own "estimated" time is the minimum), peak memory and which compute
units ran the layers, and writes the full profile as JSON plus one summary CSV row, so every number
can be traced to a job on AI Hub. tools/aihub_summary.py rebuilds the table from the saved JSON.

Runs on the HELIOS host in the AI Hub venv (needs qai-hub, numpy and onnx; the token is configured
once with `qai-hub configure`). Never run ONNX export or installs inside the flight container:
  ~/.venvs/aihub/bin/python tools/aihub_profile.py \\
      --b1 bags/aihub/yolov8n_416_b1.onnx --b12 bags/aihub/yolov8n_416_b12.onnx \\
      --calib bags/aihub/calib_frames.npz --out bags/aihub
"""

import argparse
import csv
import json
import os
import sys
import time
import traceback

import numpy as np
import qai_hub as hub

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from aihub_summary import batch_of, summarise  # noqa: E402  (same folder; one definition of the numbers)

DEVICE = 'Dragonwing RB3 Gen 2 Vision Kit'
INPUT_NAME = 'images'
COMPILE_OPTIONS = '--target_runtime tflite'


def job_ref(job):
    return f'{getattr(job, "job_id", "?")} {getattr(job, "url", "")}'.strip()


def wait_ok(job, what):
    """Wait for a job; raise with its own status message if it did not succeed."""
    status = job.wait()
    if status is None:
        status = job.get_status()
    code = str(getattr(status, 'code', status))
    ok = getattr(status, 'success', None)
    if ok is None:
        ok = 'SUCCESS' in code.upper()
    if not ok:
        raise RuntimeError(f'{what} job {job_ref(job)} ended {code}: {getattr(status, "message", "")}')
    print(f'  {what} job done')


def prepare_onnx(path, out_dir):
    """Copy of the model with graph inputs/outputs removed from value_info, checked by onnx."""
    try:
        import onnx
    except ImportError:
        raise SystemExit('onnx is not installed in this venv: ~/.venvs/aihub/bin/pip install onnx')
    model = onnx.load(path)
    io_names = {v.name for v in model.graph.input} | {v.name for v in model.graph.output}
    dup = [v for v in model.graph.value_info if v.name in io_names]
    for v in dup:
        model.graph.value_info.remove(v)
    onnx.checker.check_model(model)
    out = os.path.join(out_dir, os.path.basename(path).replace('.onnx', '_hub.onnx'))
    onnx.save(model, out)
    print(f'{path}: removed {[v.name for v in dup] or "nothing"} from value_info, checked, saved {out}')
    return out


def run_config(tag, onnx_path, calib_samples, device, out_dir, row):
    """Fills row as jobs are submitted, so a failure still leaves the job IDs to look up."""
    print(f'\n=== {tag}: {onnx_path}')
    model = onnx_path
    if calib_samples is not None:
        qjob = hub.submit_quantize_job(
            model=onnx_path,
            calibration_data={INPUT_NAME: calib_samples},
            weights_dtype=hub.QuantizeDtype.INT8,
            activations_dtype=hub.QuantizeDtype.INT8,
            name=f'pushpak-yolov8n-416-{tag}-quantize',
        )
        print(f'  quantize job {job_ref(qjob)}')
        row['quantize_job'] = qjob.job_id
        wait_ok(qjob, 'quantize')
        model = qjob.get_target_model()
    cjob = hub.submit_compile_job(model=model, device=device, options=COMPILE_OPTIONS,
                                  name=f'pushpak-yolov8n-416-{tag}-compile')
    print(f'  compile job  {job_ref(cjob)}')
    row['compile_job'] = cjob.job_id
    wait_ok(cjob, 'compile')
    target = cjob.get_target_model()
    pjob = hub.submit_inference_job(model=target, device=device, profile=True,
                                    name=f'pushpak-yolov8n-416-{tag}-profile')
    print(f'  profile job  {job_ref(pjob)}')
    row['profile_job'] = pjob.job_id
    wait_ok(pjob, 'profile')
    if not hasattr(pjob, 'download_profile'):
        raise RuntimeError(f'no download_profile on {type(pjob).__name__}; methods: '
                           f'{[m for m in dir(pjob) if not m.startswith("_")]}')
    profile = pjob.download_profile()
    with open(os.path.join(out_dir, f'profile_{tag}.json'), 'w') as f:
        json.dump(profile, f, indent=1, default=str)
    s = summarise(profile, batch_of(tag))
    row.update({k: s[k] for k in ('runs', 'median_ms', 'min_ms', 'max_ms', 'aihub_estimated_ms', 'aihub_peak_memory_mb')})
    row['compute_units'] = json.dumps(s['compute_units'])
    if s['median_ms'] is None:
        print(f'  no all_inference_times in the profile; execution_summary keys: '
              f'{sorted(profile.get("execution_summary", {}).keys())}')
    else:
        print(f'  median {s["median_ms"]:.2f} ms (min {s["min_ms"]:.2f}, max {s["max_ms"]:.2f}, {s["runs"]} runs) | '
              f'peak memory {s["aihub_peak_memory_mb"]} MB | compute units {s["compute_units"]}')


def main():
    ap = argparse.ArgumentParser(description=__doc__.split('\n\n')[0])
    ap.add_argument('--b1', required=True, help='ONNX export with batch 1')
    ap.add_argument('--b12', required=True, help='ONNX export with batch 12')
    ap.add_argument('--calib', required=True, help='npz from tools/aihub_calib_frames.py')
    ap.add_argument('--out', required=True, help='folder for the profile JSON files and the summary CSV')
    ap.add_argument('--only', nargs='*', help='run only these configs (float_b1 float_b12 int8_b1 int8_b12)')
    args = ap.parse_args()

    frames = np.load(args.calib)['images'].astype(np.float32)
    if frames.ndim != 4 or frames.shape[0] < 12:
        raise SystemExit(f'{args.calib}: need at least 12 frames of shape (3, H, W), got {frames.shape}')
    calib_b1 = [frames[i:i + 1] for i in range(frames.shape[0])]
    calib_b12 = [frames[:12]]

    os.makedirs(args.out, exist_ok=True)
    args.b1 = prepare_onnx(args.b1, args.out)
    args.b12 = prepare_onnx(args.b12, args.out)
    device = hub.Device(DEVICE)
    print(f'qai-hub {getattr(hub, "__version__", "?")}, device "{DEVICE}", compile options "{COMPILE_OPTIONS}"')
    print(f'calibration: {frames.shape[0]} frames from {args.calib}')

    configs = [('float_b1', args.b1, None), ('float_b12', args.b12, None),
               ('int8_b1', args.b1, calib_b1), ('int8_b12', args.b12, calib_b12)]
    if args.only:
        configs = [c for c in configs if c[0] in args.only]

    rows = []
    for tag, path, calib in configs:
        row = {'config': tag, 'model': os.path.basename(path), 'device': DEVICE}
        rows.append(row)
        try:
            run_config(tag, path, calib, device, args.out, row)
        except Exception as exc:  # keep going: one failed config must not lose the others
            print(f'  FAILED: {exc}')
            traceback.print_exc()
            row['error'] = str(exc)

    csv_path = os.path.join(args.out, f'e26_summary_{time.strftime("%Y-%m-%d_%H%M")}.csv')
    fields = ['config', 'model', 'device', 'quantize_job', 'compile_job', 'profile_job', 'runs',
              'median_ms', 'min_ms', 'max_ms', 'aihub_estimated_ms', 'aihub_peak_memory_mb', 'compute_units', 'error']
    with open(csv_path, 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        for r in rows:
            w.writerow({k: r.get(k, '') for k in fields})
    print(f'\nsummary written to {csv_path}')


if __name__ == '__main__':
    main()
