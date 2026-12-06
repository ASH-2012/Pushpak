#!/usr/bin/env bash
# tools/fly.sh: one simulated flight from start to finish, always in the same order:
#   a fresh gateway (checked) -> the simulation -> the recorder -> watch the search ->
#   stop the recorder, the simulation, then the gateway -> keep crops and logs -> score it.
#
# Run it from the host as ONE line:
#   docker exec -it swarm_brain_container bash /workspace/tools/fly.sh NAME [options]
#
# Options:
#   --world PATH     world SDF (default: the site world)
#   --overlay PATH   params overlay YAML (default: the site overlay); "none" = base params only
#   --param N=V      an ArduPilot default for this flight only (repeatable). The param file is
#                    restored when the script exits, including after Ctrl+C.
#   --timeout S      give up S seconds after the simulation is live (default 900)
#   --analyse LIST   comma list of sessions, speed, detections (default: all three); "none" to skip
#
# Ctrl+C at any time stops everything in the safe order and keeps whatever was recorded.
# Evidence written next to the bag:
#   bags/NAME                 the bag (every topic below)
#   bags/NAME_crops           perception crops from this flight
#   bags/NAME_sitl_run.log    the launch log (guidance, fail-safes, ArduPilot)
#   bags/NAME_gateway.log, bags/NAME_launch.log, bags/NAME_record.log
#   bags/NAME_flight.txt      settings and outcome
#   bags/NAME_report.txt      the scores

set -uo pipefail
set -m   # job control: background jobs keep SIGINT, so the recorder can be stopped cleanly

WS="${FLY_WS:-/workspace}"
SETUPS="${FLY_SETUPS:-/opt/ros/humble/setup.bash /bridge_ws/install/setup.bash $WS/install/setup.bash}"
PARAM_FILE="$WS/firmware/ardupilot_config/base_iris.param"
SITL_LOG="$WS/sitl_run.log"
SIM_LOCK="${FLY_LOCK:-/tmp/drone_sim_${DRONE_ID:-drone_00}.lock}"   # the lock launch_sim.sh takes
POLL_S="${FLY_POLL_S:-5}"       # how often the search is checked
SETTLE_S="${FLY_SETTLE_S:-3}"   # wait after starting the gateway and the recorder
TAIL_S="${FLY_TAIL_S:-5}"       # recording kept after the last waypoint
TOPICS=(/clock /sim/ground_truth/odom /radar/ego_velocity /odometry/filtered
        /mavros/vision_speed/speed_twist_cov /mavros/local_position/velocity_local
        /mavros/setpoint_velocity/cmd_vel /mavros/state /detections/survivor)

say() { echo "[fly] $*"; }
lock_holders() {  # "PID command" for every process that has the lock file open
    local p
    for p in /proc/[0-9]*; do
        if ls -l "$p/fd" 2>/dev/null | grep -qF -- "$SIM_LOCK"; then
            echo "${p#/proc/} $(tr '\0' ' ' < "$p/cmdline" 2>/dev/null)"
        fi
    done
}
die() { echo "[fly] STOP: $*" >&2; exit 2; }
usage() { sed -n '2,24p' "$0" | sed 's/^# \{0,1\}//'; }

NAME="${1:-}"
[ -n "$NAME" ] && [ "${NAME#-}" = "$NAME" ] || { usage; exit 2; }
[[ "$NAME" =~ ^[A-Za-z0-9_.-]+$ ]] || die "NAME may only use letters, digits, _ . -"
shift

WORLD="$WS/src/drone_description/worlds/site.sdf"
OVERLAY="$WS/src/drone_bringup/config/pushpak_params_site.yaml"
TIMEOUT=900
ANALYSE="sessions,speed,detections"
PARAMS=()
while [ $# -gt 0 ]; do
    case "$1" in
        --world|--overlay|--param|--timeout|--analyse)
            [ $# -ge 2 ] || die "$1 needs a value"
            case "$1" in
                --world) WORLD="$2" ;;
                --overlay) OVERLAY="$2" ;;
                --param) PARAMS+=("$2") ;;
                --timeout) TIMEOUT="$2" ;;
                --analyse) ANALYSE="$2" ;;
            esac
            shift 2 ;;
        -h|--help) usage; exit 0 ;;
        *) die "unknown option $1 (see --help)" ;;
    esac
done
[[ "$TIMEOUT" =~ ^[0-9]+$ ]] || die "--timeout must be whole seconds"

cd "$WS" || die "no $WS"
for f in $SETUPS; do [ -f "$f" ] || die "missing $f"; done
set +u
for f in $SETUPS; do . "$f"; done
set -u

BAG="bags/$NAME"
[ -e "$BAG" ] && die "$BAG already exists; pick another NAME (evidence is never overwritten)"
# Match programs that ARE the launcher or the gateway, not any command line that mentions them
# (an editor, git diff, a test run): only the interpreter + script path counts.
LAUNCHER_RE='^(/usr/bin/|/bin/)?bash ([^ ]*/)?launch_sim\.sh( |$)'
GATEWAY_RE='^(/usr/bin/)?python3 ([^ ]*/)?tools/zenoh_gateway\.py( |$)'
pgrep -f "$LAUNCHER_RE" >/dev/null && die "a simulation is already running (launch_sim.sh); stop it first"
pgrep -x arducopter >/dev/null && die "arducopter is already running; stop it first"
if [ -e "$SIM_LOCK" ] && ! flock -n "$SIM_LOCK" true; then
    # Known leak: a "tail -f .../sitl_run.log" left behind when launch_sim.sh was stopped with
    # Ctrl+C keeps the lock. Those are safe to stop; anything else is a real harness.
    others=""
    while read -r pid cmd; do
        [ -z "$pid" ] && continue
        if [[ "$cmd" =~ ^tail\ -f\ .*sitl_run\.log ]]; then
            kill "$pid" 2>/dev/null && say "stopped a leftover log viewer holding the simulation lock (pid $pid)"
        else
            others+="  $pid $cmd"$'\n'
        fi
    done < <(lock_holders)
    sleep 0.5
    if ! flock -n "$SIM_LOCK" true; then
        [ -n "$others" ] && printf '%s' "$others" >&2
        die "the simulation lock $SIM_LOCK is still held (processes above); stop them first"
    fi
fi
[ -f "$WORLD" ] || die "no world file $WORLD"
if [ "$OVERLAY" != "none" ]; then [ -f "$OVERLAY" ] || die "no overlay file $OVERLAY"; fi
mkdir -p bags detections

# ---- ArduPilot defaults for this flight only -------------------------------------------
BACKUP=""
restore_params() {
    if [ -n "$BACKUP" ] && [ -f "$BACKUP" ]; then
        cat "$BACKUP" > "$PARAM_FILE" && rm -f "$BACKUP" && say "param file restored"
        BACKUP=""
    fi
}
trap restore_params EXIT
if [ ${#PARAMS[@]} -gt 0 ]; then
    [ -f "$PARAM_FILE" ] || die "no $PARAM_FILE"
    BACKUP="$(mktemp /tmp/fly_base_iris.XXXXXX)"
    cp "$PARAM_FILE" "$BACKUP"
    work="$(mktemp /tmp/fly_param_work.XXXXXX)"
    cp "$PARAM_FILE" "$work"
    for kv in "${PARAMS[@]}"; do
        n="${kv%%=*}"; v="${kv#*=}"
        [[ "$n" =~ ^[A-Z][A-Z0-9_]*$ ]] || die "bad param name in $kv"
        [[ "$v" =~ ^-?[0-9]+(\.[0-9]+)?$ ]] || die "bad param value in $kv"
        if grep -qE "^${n}[[:space:]]" "$work"; then
            awk -v n="$n" -v v="$v" '$1 == n { print n "    " v; next } { print }' "$work" > "$work.new"
            mv "$work.new" "$work"
        else
            echo "$n    $v" >> "$work"
        fi
        say "this flight only: $n = $v"
    done
    cat "$work" > "$PARAM_FILE"   # write in place: keeps the file's owner on the host
    rm -f "$work"
fi

# ---- old crops out of the way ---------------------------------------------------------
n_old=$(find detections -maxdepth 1 -type f ! -name .gitkeep | wc -l)
if [ "$n_old" -gt 0 ]; then
    mkdir -p "bags/pre_${NAME}_crops"
    find detections -maxdepth 1 -type f ! -name .gitkeep -exec mv {} "bags/pre_${NAME}_crops/" \;
    say "moved $n_old old crops to bags/pre_${NAME}_crops"
fi

GW_PID=""; SIM_PID=""; REC_PID=""; OUTCOME="not started"; STOPPED=0

alive() { [ -n "$1" ] && kill -0 "$1" 2>/dev/null; }
stop_job() {  # stop_job PID LABEL SIGNAL WAIT_S
    local pid="$1" label="$2" sig="$3" wait_s="$4" i
    alive "$pid" || return 0
    kill -"$sig" -- -"$pid" 2>/dev/null || kill -"$sig" "$pid" 2>/dev/null
    for ((i = 0; i < wait_s * 5; i++)); do alive "$pid" || { say "$label stopped"; return 0; }; sleep 0.2; done
    say "$label did not stop on $sig in ${wait_s}s; sending TERM"
    kill -TERM -- -"$pid" 2>/dev/null || kill -TERM "$pid" 2>/dev/null
    for ((i = 0; i < 50; i++)); do alive "$pid" || { say "$label stopped"; return 0; }; sleep 0.2; done
    kill -KILL -- -"$pid" 2>/dev/null || kill -KILL "$pid" 2>/dev/null
    say "$label killed"
}
stop_all() {
    [ "$STOPPED" -eq 1 ] && return
    STOPPED=1
    stop_job "$REC_PID" "recorder" INT 20
    stop_job "$SIM_PID" "simulation" INT 60
    stop_job "$GW_PID" "gateway" INT 10
}
keep_evidence() {
    if [ -z "$REC_PID" ]; then
        say "nothing was recorded, so no evidence kept (logs: bags/${NAME}_gateway.log, bags/${NAME}_launch.log)"
        return
    fi
    mkdir -p "bags/${NAME}_crops"
    find detections -maxdepth 1 -type f ! -name .gitkeep -exec mv {} "bags/${NAME}_crops/" \;
    [ -f "$SITL_LOG" ] && cp "$SITL_LOG" "bags/${NAME}_sitl_run.log"
    {
        echo "flight:   $NAME"
        echo "date:     $(date -Is)"
        c=""
        command -v git >/dev/null 2>&1 && c="$(git -C "$WS" rev-parse --short HEAD 2>/dev/null)"
        echo "commit:   ${c:-unknown here (note it from the host: git rev-parse --short HEAD)}"
        echo "world:    $WORLD"
        echo "overlay:  $OVERLAY"
        echo "params:   ${PARAMS[*]:-none}"
        echo "topics:   ${TOPICS[*]}"
        echo "outcome:  $OUTCOME"
        echo "crops:    $(find "bags/${NAME}_crops" -type f | wc -l)"
    } > "bags/${NAME}_flight.txt"
    say "evidence kept: $BAG, bags/${NAME}_crops, bags/${NAME}_sitl_run.log, bags/${NAME}_flight.txt"
}
finish() {
    stop_all
    keep_evidence
    restore_params
}
on_interrupt() {
    echo
    OUTCOME="stopped by Ctrl+C"
    say "Ctrl+C: stopping in order (recorder, simulation, gateway)"
    trap '' INT
    finish
    exit 130
}
trap on_interrupt INT TERM

# ---- 1. a fresh gateway, checked --------------------------------------------------------
pkill -f "$GATEWAY_RE" 2>/dev/null && sleep 1
python3 tools/zenoh_gateway.py --pose-drone-id 1 > "bags/${NAME}_gateway.log" 2>&1 < /dev/null &
GW_PID=$!
sleep "$SETTLE_S"
if ! alive "$GW_PID"; then
    tail -5 "bags/${NAME}_gateway.log" >&2
    OUTCOME="gateway did not start"; finish; die "the gateway did not start (log above)"
fi
say "gateway running: $(pgrep -af "$GATEWAY_RE" | head -1)"

# ---- 2. the simulation ----------------------------------------------------------------
OV_ARG=()
[ "$OVERLAY" != "none" ] && OV_ARG=("params_overlay:=$OVERLAY")
BOOT_TIMEOUT="${BOOT_TIMEOUT:-40}" ./launch_sim.sh drone_id:=1 auto_takeoff:=true "world:=$WORLD" "${OV_ARG[@]}" \
    > "bags/${NAME}_launch.log" 2>&1 < /dev/null &
SIM_PID=$!
say "simulation starting (world $(basename "$WORLD")); waiting for it to go live"
t0=$(date +%s)
until grep -aq 'simulation live' "bags/${NAME}_launch.log"; do
    if ! alive "$SIM_PID"; then
        tail -8 "bags/${NAME}_launch.log" >&2
        OUTCOME="simulation failed to start"; finish; die "the simulation failed to start (log above)"
    fi
    if [ $(( $(date +%s) - t0 )) -gt 400 ]; then
        OUTCOME="simulation not live after 400 s"; finish; die "the simulation was not live after 400 s"
    fi
    sleep 2
done
say "simulation live after $(( $(date +%s) - t0 )) s"

# ---- 3. the recorder ------------------------------------------------------------------
ros2 bag record -o "$BAG" "${TOPICS[@]}" > "bags/${NAME}_record.log" 2>&1 < /dev/null &
REC_PID=$!
sleep "$SETTLE_S"
if ! alive "$REC_PID"; then
    tail -5 "bags/${NAME}_record.log" >&2
    OUTCOME="recorder did not start"; finish; die "the recorder did not start (log above)"
fi
say "recording $BAG"

# ---- 4. watch the search ----------------------------------------------------------------
t_live=$(date +%s); last_print=0; OUTCOME="running"
while true; do
    sleep "$POLL_S"
    el=$(( $(date +%s) - t_live ))
    if ! alive "$SIM_PID"; then OUTCOME="the simulation stopped by itself after ${el}s"; break; fi
    fs=$(grep -aE 'FS-[0-9]+:' "$SITL_LOG" 2>/dev/null | tail -1)
    if [ -n "$fs" ]; then OUTCOME="fail-safe after ${el}s: ${fs##*] }"; break; fi
    wp=$(grep -aoE 'waypoint [0-9]+/[0-9]+' "$SITL_LOG" 2>/dev/null | tail -1)
    if [[ "$wp" =~ ^waypoint\ ([0-9]+)/([0-9]+)$ ]] && [ "${BASH_REMATCH[2]}" -gt 0 ] \
            && [ "${BASH_REMATCH[1]}" = "${BASH_REMATCH[2]}" ]; then
        OUTCOME="search complete ($wp) after ${el}s"
        say "$wp: recording ${TAIL_S} s more"
        sleep "$TAIL_S"
        break
    fi
    if [ "$el" -gt "$TIMEOUT" ]; then OUTCOME="timeout after ${el}s (last: ${wp:-no waypoint})"; break; fi
    if [ $((el - last_print)) -ge 30 ]; then
        air="not yet"; grep -aq 'airborne at' "$SITL_LOG" 2>/dev/null && air="yes"
        say "${el}s: airborne ${air}; ${wp:-no waypoint yet}"
        last_print=$el
    fi
done
say "outcome: $OUTCOME"

# ---- 5. stop in order, keep the evidence -------------------------------------------------
trap '' INT
finish
trap 'echo; say "scoring interrupted; the evidence is already kept"; exit 130' INT TERM

# ---- 6. score it ----------------------------------------------------------------------
if [ "$ANALYSE" = "none" ]; then exit 0; fi
if [ ! -f "$BAG/metadata.yaml" ]; then
    say "no $BAG/metadata.yaml: the bag was not closed cleanly; try: ros2 bag reindex $BAG"
    exit 1
fi
{
    echo "== $NAME: $OUTCOME"
    case ",$ANALYSE," in *,sessions,*) python3 tools/eval_bag_sessions.py "$BAG" ;; esac
    case ",$ANALYSE," in *,speed,*) python3 tools/eval_speed_tracking.py "$BAG" ;; esac
    case ",$ANALYSE," in *,detections,*)
        python3 tools/eval_detections.py "$BAG" --world "$WORLD" --track --crops "bags/${NAME}_crops" ;;
    esac
} 2>&1 | grep -v 'rosbag2_storage' | tee "bags/${NAME}_report.txt"
say "report saved: bags/${NAME}_report.txt"
