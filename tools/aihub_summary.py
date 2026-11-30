# tools/aihub_summary.py
"""Summarise saved Qualcomm AI Hub profiles (evidence E26) from their JSON files.

Reads profile_<config>.json written by tools/aihub_profile.py and, if given, that run's summary CSV
for the job IDs. For each configuration it reports the inference time over all profiled runs
(median, minimum, maximum, number of runs, and the median per image for batched inputs), AI Hub's
own "estimated_inference_time" (which is the minimum of the runs, not a typical value), AI Hub's
estimated peak memory, and how many layers ran on each compute unit. We quote the median.

Standard library only:
  python3 tools/aihub_summary.py bags/aihub [--jobs bags/aihub/e26_summary_2026-11-30_2336.csv] [--csv OUT]
"""

import argparse
import csv
import json
import os
import statistics
from collections import Counter

CONFIGS = ('float_b1', 'float_b12', 'int8_b1', 'int8_b12')


def batch_of(config):
    return int(config.rsplit('_b', 1)[1])


def summarise(profile, batch=1):
    s = profile.get('execution_summary', {})
    detail = profile.get('execution_detail', [])
    times = [t / 1000.0 for t in s.get('all_inference_times', [])]
    est = s.get('estimated_inference_time')
    mem = s.get('estimated_inference_peak_memory')
    units = Counter(str(layer.get('compute_unit', '?')) for layer in detail if isinstance(layer, dict))
    median = statistics.median(times) if times else None
    return {
        'runs': len(times),
        'median_ms': median,
        'min_ms': min(times) if times else None,
        'max_ms': max(times) if times else None,
        'median_per_image_ms': None if median is None else median / batch,
        'aihub_estimated_ms': None if est is None else est / 1000.0,
        'aihub_peak_memory_mb': None if mem is None else mem / 1e6,
        'compute_units': dict(units),
    }


def read_jobs(path):
    if not path:
        return {}
    with open(path, newline='') as f:
        return {row['config']: row for row in csv.DictReader(f)}


def fmt(x, nd=1):
    return '-' if x is None else f'{x:.{nd}f}'


def main():
    ap = argparse.ArgumentParser(description=__doc__.split('\n\n')[0])
    ap.add_argument('folder', help='folder holding profile_<config>.json')
    ap.add_argument('--jobs', help="the run's e26_summary_*.csv, for the job IDs")
    ap.add_argument('--csv', help='write the summary here as CSV')
    args = ap.parse_args()

    jobs = read_jobs(args.jobs)
    rows = []
    for config in CONFIGS:
        path = os.path.join(args.folder, f'profile_{config}.json')
        if not os.path.exists(path):
            print(f'{config}: no {path}')
            continue
        with open(path) as f:
            s = summarise(json.load(f), batch_of(config))
        j = jobs.get(config, {})
        s.update({'config': config, 'quantize_job': j.get('quantize_job', ''),
                  'compile_job': j.get('compile_job', ''), 'profile_job': j.get('profile_job', '')})
        rows.append(s)

    print('| Config | Median ms (min-max), runs | Per image ms | AI Hub "estimated" ms | Peak MB | Compute units | Jobs |')
    print('|---|---|---|---|---|---|---|')
    for r in rows:
        units = ', '.join(f'{k} {v}' for k, v in sorted(r['compute_units'].items(), key=lambda kv: -kv[1]))
        job_ids = ' / '.join(x for x in (r['quantize_job'], r['compile_job'], r['profile_job']) if x) or '-'
        print(f"| {r['config']} | {fmt(r['median_ms'])} ({fmt(r['min_ms'])}-{fmt(r['max_ms'])}), {r['runs']} | "
              f"{fmt(r['median_per_image_ms'], 2)} | {fmt(r['aihub_estimated_ms'], 2)} | {fmt(r['aihub_peak_memory_mb'])} | "
              f"{units} | {job_ids} |")

    if args.csv:
        fields = ['config', 'runs', 'median_ms', 'min_ms', 'max_ms', 'median_per_image_ms', 'aihub_estimated_ms',
                  'aihub_peak_memory_mb', 'compute_units', 'quantize_job', 'compile_job', 'profile_job']
        with open(args.csv, 'w', newline='') as f:
            w = csv.DictWriter(f, fieldnames=fields)
            w.writeheader()
            for r in rows:
                w.writerow({k: (json.dumps(r[k]) if k == 'compute_units' else r[k]) for k in fields})
        print(f'\nwritten {args.csv}')


if __name__ == '__main__':
    main()
