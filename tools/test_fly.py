# tools/test_fly.py
"""Tests for tools/fly.sh against stub programs (no ROS, no simulator).

Each test builds a small fake workspace: a launch_sim.sh that "flies" three waypoints, a
gateway that waits, and a ros2 that "records" until SIGINT. The script must start them in
order, stop them in order (recorder, simulation, gateway), keep the evidence and restore
the ArduPilot param file.

Run these with no flight in progress: fly.sh refuses to start next to a running arducopter,
and it restarts any running command-post gateway.
"""

import os
import signal
import subprocess
import time
from pathlib import Path

import pytest

FLY = Path(__file__).resolve().parent / 'fly.sh'

LAUNCH_STUB = r'''#!/usr/bin/env bash
if [ -n "${STUB_DIE:-}" ]; then echo "[launch_sim] FATAL: stub refuses to start"; exit 5; fi
echo $$ > pids/sim
LOG=./sitl_run.log
: > "$LOG"
trap 'echo "[launch_sim] shutting down"; exit 130' INT TERM
sleep 0.3
echo "[launch_sim] IMU sensor registered on attempt 1 - simulation live."
echo "args: $*"
echo "param now: $(grep VISO_DELAY_MS firmware/ardupilot_config/base_iris.param)"
echo "[brain] airborne at t=12.0: exploring" >> "$LOG"
for i in 1 2 3; do
  sleep 0.5
  echo "[brain] guidance: moving waypoint $i/3 est (0,0)" >> "$LOG"
  if [ "$i" = 1 ] && [ -n "${STUB_FS:-}" ]; then
    echo "[brain_node-1] [ERROR] [1.0] [pushpak_brain]: FS-2: isolated (no peers); holding zero velocity" >> "$LOG"
  fi
  echo crop > "detections/crop_$i.jpg"
done
while true; do sleep 0.1; done
'''

ROS2_STUB = r'''#!/usr/bin/env bash
if [ "$1 $2" = "bag record" ]; then
  echo $$ > "$STUB_WS/pids/rec"
  shift 2; out=""
  while [ $# -gt 0 ]; do case "$1" in -o) out="$2"; shift 2;; *) shift;; esac; done
  mkdir -p "$out"
  trap 'echo "version: 5" > "$out/metadata.yaml"; exit 0' INT
  while true; do sleep 0.1; done
fi
'''

GATEWAY_STUB = '''import os, sys, time
open('pids/gw', 'w').write(str(os.getpid()))
try:
    while True:
        time.sleep(0.1)
except KeyboardInterrupt:
    sys.exit(0)
'''


@pytest.fixture
def ws(tmp_path):
    for d in ('bin', 'tools', 'bags', 'detections', 'pids', 'firmware/ardupilot_config',
              'src/drone_description/worlds', 'src/drone_bringup/config'):
        (tmp_path / d).mkdir(parents=True)
    (tmp_path / 'setup.bash').write_text(f'export PATH={tmp_path}/bin:$PATH\n')
    (tmp_path / 'firmware/ardupilot_config/base_iris.param').write_text(
        'VISO_TYPE        1\nVISO_DELAY_MS    0\nEK3_SRC1_VELXY   6\n')
    for f in ('src/drone_description/worlds/site.sdf', 'src/drone_bringup/config/pushpak_params_site.yaml',
              'detections/.gitkeep', 'detections/old_crop.jpg'):
        (tmp_path / f).write_text('x\n')
    (tmp_path / 'launch_sim.sh').write_text(LAUNCH_STUB)
    (tmp_path / 'bin/ros2').write_text(ROS2_STUB)
    (tmp_path / 'tools/zenoh_gateway.py').write_text(GATEWAY_STUB)
    for t in ('eval_bag_sessions', 'eval_speed_tracking', 'eval_detections'):
        (tmp_path / f'tools/{t}.py').write_text(f"import sys; print('{t}', ' '.join(sys.argv[1:]))\n")
    os.chmod(tmp_path / 'launch_sim.sh', 0o755)
    os.chmod(tmp_path / 'bin/ros2', 0o755)
    return tmp_path


def start(ws, *args, extra_env=None):
    env = dict(os.environ, FLY_WS=str(ws), FLY_SETUPS=str(ws / 'setup.bash'), STUB_WS=str(ws),
               FLY_LOCK=str(ws / 'sim.lock'),
               FLY_POLL_S='0.3', FLY_SETTLE_S='0.3', FLY_TAIL_S='0.1')
    env.update(extra_env or {})
    return subprocess.Popen(['bash', str(FLY), *args], cwd=ws, env=env,
                            stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)


def all_stopped(ws):
    for name in ('sim', 'rec', 'gw'):
        f = ws / 'pids' / name
        if f.exists():
            try:
                os.kill(int(f.read_text().strip()), 0)
                return False
            except ProcessLookupError:
                pass
    return True


def param_line(ws):
    text = (ws / 'firmware/ardupilot_config/base_iris.param').read_text()
    return [ln for ln in text.splitlines() if ln.startswith('VISO_DELAY_MS')][0]


def test_full_flight_keeps_evidence_and_restores_params(ws):
    p = start(ws, 'f1', '--param', 'VISO_DELAY_MS=180')
    out, _ = p.communicate(timeout=60)
    assert p.returncode == 0, out
    assert 'search complete (waypoint 3/3)' in out
    assert out.index('recorder stopped') < out.index('simulation stopped') < out.index('gateway stopped')
    assert 'VISO_DELAY_MS    180' in (ws / 'bags/f1_launch.log').read_text()
    assert param_line(ws) == 'VISO_DELAY_MS    0'
    assert (ws / 'bags/f1/metadata.yaml').exists()
    assert sorted(x.name for x in (ws / 'bags/f1_crops').iterdir()) == ['crop_1.jpg', 'crop_2.jpg', 'crop_3.jpg']
    assert (ws / 'bags/pre_f1_crops/old_crop.jpg').exists()
    assert (ws / 'detections/.gitkeep').exists()
    flight = (ws / 'bags/f1_flight.txt').read_text()
    assert 'params:   VISO_DELAY_MS=180' in flight and 'outcome:  search complete' in flight
    report = (ws / 'bags/f1_report.txt').read_text()
    assert 'eval_speed_tracking bags/f1' in report and '--crops bags/f1_crops' in report
    assert all_stopped(ws)


def test_ctrl_c_stops_in_order_and_restores_params(ws):
    p = start(ws, 'f2', '--param', 'VISO_DELAY_MS=120', '--analyse', 'none')
    deadline = time.time() + 20
    while not (ws / 'bags/f2').exists() and time.time() < deadline:
        time.sleep(0.05)
    time.sleep(0.4)
    p.send_signal(signal.SIGINT)
    out, _ = p.communicate(timeout=60)
    assert p.returncode == 130, out
    assert 'stopped by Ctrl+C' in (ws / 'bags/f2_flight.txt').read_text()
    assert (ws / 'bags/f2/metadata.yaml').exists(), 'the recorder must be stopped with SIGINT'
    assert param_line(ws) == 'VISO_DELAY_MS    0'
    assert all_stopped(ws)


def test_fail_safe_ends_the_flight(ws):
    p = start(ws, 'f3', '--analyse', 'none', extra_env={'STUB_FS': '1'})
    out, _ = p.communicate(timeout=60)
    assert p.returncode == 0, out
    assert 'fail-safe' in out and 'FS-2: isolated' in out
    assert all_stopped(ws)


def test_refuses_to_overwrite_a_bag(ws):
    (ws / 'bags/f4').mkdir()
    p = start(ws, 'f4')
    out, _ = p.communicate(timeout=20)
    assert p.returncode == 2 and 'already exists' in out
    assert not (ws / 'pids/gw').exists()


def test_rejects_a_bad_param(ws):
    p = start(ws, 'f5', '--param', 'VISO_DELAY_MS=abc')
    out, _ = p.communicate(timeout=20)
    assert p.returncode == 2 and 'bad param value' in out
    assert param_line(ws) == 'VISO_DELAY_MS    0'


def hold_lock(ws, program):
    """A process that takes the simulation lock and then becomes `program` (keeping the lock)."""
    lock = ws / 'sim.lock'
    # a blocking flock: the check below briefly takes the lock too, and must not make the helper give up
    p = subprocess.Popen(['bash', '-c', f'exec 9>>"{lock}"; flock 9; exec {program}'], cwd=ws)
    deadline = time.time() + 5
    while time.time() < deadline:
        if p.poll() is not None:
            raise AssertionError(f'the helper exited ({p.returncode}) before taking the lock')
        r = subprocess.run(['flock', '-n', str(lock), 'true'])
        if r.returncode != 0:
            return p
        time.sleep(0.05)
    p.kill()
    raise AssertionError('the helper never took the lock')


def test_clears_a_leftover_log_viewer_holding_the_lock(ws):
    (ws / 'sitl_run.log').write_text('')
    viewer = hold_lock(ws, f'tail -f {ws}/sitl_run.log')
    try:
        p = start(ws, 'f6', '--analyse', 'none')
        out, _ = p.communicate(timeout=60)
        assert p.returncode == 0, out
        assert 'leftover log viewer' in out and 'search complete' in out
        assert viewer.wait(timeout=5) is not None
    finally:
        if viewer.poll() is None:
            viewer.kill()


def test_refuses_when_another_harness_holds_the_lock(ws):
    holder = hold_lock(ws, 'sleep 30')
    try:
        p = start(ws, 'f7')
        out, _ = p.communicate(timeout=20)
        assert p.returncode == 2 and 'still held' in out and 'sleep 30' in out
        assert not (ws / 'pids/gw').exists()
        assert holder.poll() is None, 'a real harness must not be killed'
    finally:
        holder.kill()


def test_a_failed_start_keeps_no_evidence(ws):
    p = start(ws, 'f8', extra_env={'STUB_DIE': '1'})
    out, _ = p.communicate(timeout=30)
    assert p.returncode == 2 and 'failed to start' in out
    assert 'nothing was recorded' in out
    assert not (ws / 'bags/f8_flight.txt').exists() and not (ws / 'bags/f8_crops').exists()
    assert (ws / 'bags/f8_launch.log').exists()
    assert all_stopped(ws)


def test_ignores_programs_that_only_mention_the_launcher_or_gateway(ws):
    """An editor or a test command that names launch_sim.sh or the gateway must neither block
    a flight nor be killed by it."""
    bystander = subprocess.Popen(['bash', '-c', 'sleep 30; echo launch_sim.sh tools/zenoh_gateway.py'])
    try:
        p = start(ws, 'f9', '--analyse', 'none')
        out, _ = p.communicate(timeout=60)
        assert p.returncode == 0, out
        assert 'search complete' in out
        assert bystander.poll() is None, 'a bystander process was killed'
    finally:
        bystander.kill()
