#!/bin/bash
# Start run_bigrun.sh detached on the GPU machine you are on. Does not rent, upload or pay for anything.
#   bash bigrun/launch_bigrun.sh bigrun/bigrun.env          start (or resume: every stage skips finished work)
#   bash bigrun/launch_bigrun.sh bigrun/bigrun.env --fg     run in the foreground
#   tail -f $BR_OUT/pipeline.log | grep --line-buffered ^PIPE
# Settings come ONLY from ENV_FILE (it is sourced last, so it overrides anything set inline). Renting machines and
# backing up results are up to you; set MAX_USD / BR_RATE for the built-in spend cap.
set -eu
ENVF=${1:?usage: launch_bigrun.sh ENV_FILE [--fg]}; set -a; . "$ENVF"; set +a
HERE=$(cd "$(dirname "$0")" && pwd)
: "${BR_OUT:?}" "${BR_DATA:?}"; mkdir -p "$BR_OUT"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader > "$BR_OUT/gpu.txt" 2>/dev/null || echo "no nvidia-smi" > "$BR_OUT/gpu.txt"
if [ "${2:-}" = "--fg" ]; then bash "$HERE/run_bigrun.sh" 2>&1 | tee -a "$BR_OUT/pipeline.log"; exit "${PIPESTATUS[0]}"; fi
(setsid nohup bash "$HERE/run_bigrun.sh" >> "$BR_OUT/pipeline.log" 2>&1 < /dev/null & echo $! > "$BR_OUT/launcher.pid")
echo "LAUNCHED pid $(cat "$BR_OUT/launcher.pid") size=${BR_SIZE:-b300} stage=${BR_STAGE:-bench} log=$BR_OUT/pipeline.log"
