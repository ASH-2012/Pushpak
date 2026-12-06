# tools/aihub_profile.py
"""Profile the flight detector (YOLOv8n, 416 x 416) on a hosted Qualcomm device through Qualcomm AI Hub.

Configurations, each compiled for one runtime and profiled on the real device (default: the first four):
  float_b1, float_b12   the model as exported; batch 12 is the flight setting (12 rotations, one call)
  int8_b1,  int8_b12    weights and activations quantized to INT8 (w8a8) by an AI Hub quantize job
  w8a16_b1, w8a16_b12   INT8 weights, 16-bit activations (w8a16)

--runtime tflite (default, LiteRT) or qnn (a Qualcomm AI Engine Direct DLC). AI Hub's
quantization guide lists TFLite with int8 activations only, so the w8a16 configurations need qnn.

Calibration frames come from tools/aihub_calib_frames.py (plain letterboxed frames, --calib) or,
better, from tools/aihub_accuracy_frames.py (--calib-batches): the 12 rotated images perception
really sends, one batch per frame. INT8 accuracy is measured separately (tools/aihub_accuracy.py).

--split-outputs: YOLOv8's single output packs box coordinates (0-416 px) and class scores (0-1)
into one tensor, so INT8 gives both one scale of about 1.66 and every class score rounds to 0: the
INT8 model profiled on 30 Nov found nobody (measurement 11). With this flag the final Concat is
removed and boxes and scores become two outputs, each quantized with its own scale. The float
model computes exactly the same numbers either way (checked with onnxruntime when it is installed).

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
  ~/.venvs/aihub/bin/python tools/aihub_profile.py --runtime qnn --split-outputs --only int8_b12 w8a16_b12 \\
      --b1 bags/aihub/yolov8n_416_b1.onnx --b12 bags/aihub/yolov8n_416_b12.onnx \\
      --calib-batches bags/aihub/calib_rot_frames.npz --out bags/aihub/m11c
  ~/.venvs/aihub/bin/python tools/aihub_profile.py \\
      --b1 bags/aihub/yolov8n_416_b1.onnx --b12 bags/aihub/yolov8n_416_b12.onnx \\
      --calib bags/aihub/calib_frames.npz --out bags/aihub
  ~/.venvs/aihub/bin/python tools/aihub_profile.py --split-outputs --only int8_b1 int8_b12 \\
      --b1 bags/aihub/yolov8n_416_b1.onnx --b12 bags/aihub/yolov8n_416_b12.onnx \\
      --calib-batches bags/aihub/calib_rot_frames.npz --out bags/aihub/e26b
"""

import argparse
import csv
import json
import os
import sys
import time
import traceback

import numpy as np

try:
    import qai_hub as hub
except ImportError:  # the pure functions below are tested without it
    hub = None

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from aihub_summary import batch_of, summarise  # noqa: E402  (same folder; one definition of the numbers)

DEVICE = 'Dragonwing RB3 Gen 2 Vision Kit'
INPUT_NAME = 'images'
RUNTIMES = {'tflite': '--target_runtime tflite', 'qnn': '--target_runtime qnn_dlc'}
ALL_CONFIGS = ('float_b1', 'float_b12', 'int8_b1', 'int8_b12', 'w8a16_b1', 'w8a16_b12')
DEFAULT_CONFIGS = ALL_CONFIGS[:4]
ACTIVATIONS = {'float': None, 'int8': 'INT8', 'w8a16': 'INT16'}  # QuantizeDtype member per config prefix


def select_configs(only, runtime):
    """[(tag, batch, activations)] in a fixed order; activations is None (float), 'INT8' or 'INT16'."""
    if runtime not in RUNTIMES:
        raise SystemExit(f'unknown runtime {runtime!r}; choose from {sorted(RUNTIMES)}')
    wanted = list(only) if only else list(DEFAULT_CONFIGS)
    unknown = [c for c in wanted if c not in ALL_CONFIGS]
    if unknown:
        raise SystemExit(f'unknown configuration(s) {unknown}; choose from {list(ALL_CONFIGS)}')
    if runtime == 'tflite' and any(c.startswith('w8a16') for c in wanted):
        raise SystemExit('w8a16 needs --runtime qnn: AI Hub compiles TFLite with int8 activations only')
    out = []
    for tag in ALL_CONFIGS:
        if tag in wanted:
            prefix, batch = tag.rsplit('_b', 1)
            out.append((tag, int(batch), ACTIVATIONS[prefix]))
    return out


def job_tag(tag, runtime):
    """Name used for jobs and profile files: the configuration, plus the runtime when it is not TFLite."""
    return tag if runtime == 'tflite' else f'{tag}_{runtime}'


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


def split_concat_output(model, output='output0'):
    """Replace the final Concat(boxes, sigmoid scores) that makes `output` with two graph outputs,
    'boxes' (B, 4, A) and 'scores' (B, C, A). Returns the model (changed in place)."""
    from onnx import helper
    g = model.graph
    node = next((n for n in g.node if output in n.output), None)
    if node is None or node.op_type != 'Concat' or len(node.input) != 2:
        raise SystemExit(f'{output} is not made by a two-input Concat; cannot split it')
    axis = next((a.i for a in node.attribute if a.name == 'axis'), None)
    if axis != 1:
        raise SystemExit(f'the Concat making {output} joins axis {axis}, expected 1')
    producer = {o: n.op_type for n in g.node for o in n.output}
    sig = [i for i in node.input if producer.get(i) == 'Sigmoid']
    if len(sig) != 1:
        got = [producer.get(i) for i in node.input]
        raise SystemExit(f'expected exactly one Sigmoid input to the Concat, got {got}')
    scores_in = sig[0]
    boxes_in = next(i for i in node.input if i != scores_in)
    out_vi = next(o for o in g.output if o.name == output)
    dims = [d.dim_value for d in out_vi.type.tensor_type.shape.dim]
    if len(dims) != 3 or dims[1] <= 4 or 0 in dims:
        raise SystemExit(f'{output} has shape {dims}; expected a static (B, 4 + classes, A)')
    elem = out_vi.type.tensor_type.elem_type
    g.node.remove(node)
    g.output.remove(out_vi)
    for v in [v for v in g.value_info if v.name == output]:
        g.value_info.remove(v)
    g.node.extend([helper.make_node('Identity', [boxes_in], ['boxes'], name='pushpak_split_boxes'),
                   helper.make_node('Identity', [scores_in], ['scores'], name='pushpak_split_scores')])
    g.output.extend([helper.make_tensor_value_info('boxes', elem, [dims[0], 4, dims[2]]),
                     helper.make_tensor_value_info('scores', elem, [dims[0], dims[1] - 4, dims[2]])])
    return model


def check_split(original, split):
    """With onnxruntime: concat(boxes, scores) of the split model must equal output0 exactly."""
    try:
        import onnxruntime as ort
    except ImportError:
        print('  onnxruntime not installed in this venv: equivalence check skipped')
        return None
    a = ort.InferenceSession(original, providers=['CPUExecutionProvider'])
    b = ort.InferenceSession(split, providers=['CPUExecutionProvider'])
    inp = a.get_inputs()[0]
    x = np.random.default_rng(0).random(inp.shape, dtype=np.float32)
    want = a.run(None, {inp.name: x})[0]
    boxes, scores = b.run(['boxes', 'scores'], {inp.name: x})
    diff = float(np.max(np.abs(np.concatenate([boxes, scores], axis=1) - want)))
    print(f'  split check: max |difference| {diff:g} on a random input')
    if diff > 1e-5:
        raise SystemExit('the split model does not reproduce output0')
    return diff


def prepare_onnx(path, out_dir, split=False):
    """Copy of the model with graph inputs/outputs removed from value_info (and the output split
    in two when asked), checked by onnx."""
    try:
        import onnx
    except ImportError:
        raise SystemExit('onnx is not installed in this venv: ~/.venvs/aihub/bin/pip install onnx')
    model = onnx.load(path)
    if split:
        split_concat_output(model)
    io_names = {v.name for v in model.graph.input} | {v.name for v in model.graph.output}
    dup = [v for v in model.graph.value_info if v.name in io_names]
    for v in dup:
        model.graph.value_info.remove(v)
    onnx.checker.check_model(model)
    suffix = '_split_hub.onnx' if split else '_hub.onnx'
    out = os.path.join(out_dir, os.path.basename(path).replace('.onnx', suffix))
    onnx.save(model, out)
    print(f'{path}: removed {[v.name for v in dup] or "nothing"} from value_info'
          f'{", split output0 into boxes + scores" if split else ""}, checked, saved {out}')
    if split:
        check_split(path, out)
    return out


def calib_from_batches(path):
    """Calibration samples from tools/aihub_accuracy_frames.py output: (batch-1 list, batch-12 list)."""
    images = np.load(path)['images']
    if images.ndim != 5 or images.shape[1] != 12 or images.shape[-1] != 3:
        raise SystemExit(f'{path}: expected images (N, 12, H, W, 3), got {images.shape}')
    b12 = [np.ascontiguousarray(images[i].transpose(0, 3, 1, 2), dtype=np.float32) / 255.0
           for i in range(images.shape[0])]
    b1 = [b[k:k + 1] for b in b12 for k in range(b.shape[0])]
    return b1, b12


def run_config(tag, onnx_path, calib_samples, activations, device, runtime, out_dir, row):
    """Fills row as jobs are submitted, so a failure still leaves the job IDs to look up."""
    name = job_tag(tag, runtime)
    print(f'\n=== {name}: {onnx_path}')
    model = onnx_path
    if activations is not None:
        act = getattr(hub.QuantizeDtype, activations, None)
        if act is None:
            raise RuntimeError(f'this qai-hub has no QuantizeDtype.{activations}; it has '
                               f'{[m for m in dir(hub.QuantizeDtype) if not m.startswith("_")]}')
        qjob = hub.submit_quantize_job(
            model=onnx_path,
            calibration_data={INPUT_NAME: calib_samples},
            weights_dtype=hub.QuantizeDtype.INT8,
            activations_dtype=act,
            name=f'pushpak-yolov8n-416-{name}-quantize',
        )
        print(f'  quantize job {job_ref(qjob)}')
        row['quantize_job'] = qjob.job_id
        wait_ok(qjob, 'quantize')
        model = qjob.get_target_model()
    cjob = hub.submit_compile_job(model=model, device=device, options=RUNTIMES[runtime],
                                  name=f'pushpak-yolov8n-416-{name}-compile')
    print(f'  compile job  {job_ref(cjob)}')
    row['compile_job'] = cjob.job_id
    wait_ok(cjob, 'compile')
    target = cjob.get_target_model()
    pjob = hub.submit_inference_job(model=target, device=device, profile=True,
                                    name=f'pushpak-yolov8n-416-{name}-profile')
    print(f'  profile job  {job_ref(pjob)}')
    row['profile_job'] = pjob.job_id
    wait_ok(pjob, 'profile')
    if not hasattr(pjob, 'download_profile'):
        raise RuntimeError(f'no download_profile on {type(pjob).__name__}; methods: '
                           f'{[m for m in dir(pjob) if not m.startswith("_")]}')
    profile = pjob.download_profile()
    with open(os.path.join(out_dir, f'profile_{name}.json'), 'w') as f:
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
    cal = ap.add_mutually_exclusive_group(required=True)
    cal.add_argument('--calib', help='npz from tools/aihub_calib_frames.py (plain frames)')
    cal.add_argument('--calib-batches', help='npz from tools/aihub_accuracy_frames.py (the 12 flight rotations)')
    ap.add_argument('--split-outputs', action='store_true', help='boxes and scores as two outputs (see above)')
    ap.add_argument('--out', required=True, help='folder for the profile JSON files and the summary CSV')
    ap.add_argument('--only', nargs='*', help=f'run only these configurations ({" ".join(ALL_CONFIGS)}); '
                                               f'default {" ".join(DEFAULT_CONFIGS)}')
    ap.add_argument('--runtime', default='tflite', choices=sorted(RUNTIMES), help='compile target (see above)')
    args = ap.parse_args()
    configs = select_configs(args.only, args.runtime)
    if hub is None:
        raise SystemExit('qai_hub is not installed: run this with ~/.venvs/aihub/bin/python')

    if args.calib:
        frames = np.load(args.calib)['images'].astype(np.float32)
        if frames.ndim != 4 or frames.shape[0] < 12:
            raise SystemExit(f'{args.calib}: need at least 12 frames of shape (3, H, W), got {frames.shape}')
        calib_b1 = [frames[i:i + 1] for i in range(frames.shape[0])]
        calib_b12 = [frames[:12]]
        source = f'{frames.shape[0]} plain frames from {args.calib}'
    else:
        calib_b1, calib_b12 = calib_from_batches(args.calib_batches)
        source = f'{len(calib_b12)} frames x 12 rotations from {args.calib_batches}'

    batches = {batch for _, batch, _ in configs}
    os.makedirs(args.out, exist_ok=True)
    if 1 in batches:
        args.b1 = prepare_onnx(args.b1, args.out, args.split_outputs)
    if 12 in batches:
        args.b12 = prepare_onnx(args.b12, args.out, args.split_outputs)
    device = hub.Device(DEVICE)
    print(f'qai-hub {getattr(hub, "__version__", "?")}, device "{DEVICE}", '
          f'compile options "{RUNTIMES[args.runtime]}"')
    print(f'calibration: {source}; outputs {"split (boxes + scores)" if args.split_outputs else "as exported"}')

    rows = []
    for tag, batch, activations in configs:
        path = args.b1 if batch == 1 else args.b12
        calib = None if activations is None else (calib_b1 if batch == 1 else calib_b12)
        row = {'config': tag, 'runtime': args.runtime, 'activations': activations or 'float',
               'model': os.path.basename(path), 'device': DEVICE}
        rows.append(row)
        try:
            run_config(tag, path, calib, activations, device, args.runtime, args.out, row)
        except Exception as exc:  # keep going: one failed config must not lose the others
            print(f'  FAILED: {exc}')
            traceback.print_exc()
            row['error'] = str(exc)

    csv_path = os.path.join(args.out, f'e26_summary_{time.strftime("%Y-%m-%d_%H%M")}.csv')
    fields = ['config', 'runtime', 'activations', 'model', 'device', 'quantize_job', 'compile_job', 'profile_job', 'runs',
              'median_ms', 'min_ms', 'max_ms', 'aihub_estimated_ms', 'aihub_peak_memory_mb', 'compute_units', 'error']
    with open(csv_path, 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        for r in rows:
            w.writerow({k: r.get(k, '') for k in fields})
    print(f'\nsummary written to {csv_path}')


if __name__ == '__main__':
    main()
