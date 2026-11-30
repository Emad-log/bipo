#!/bin/bash
# Run one trainer on BR_NGPU GPUs of THIS machine (2026-11-10).   PY=... BR_NGPU=8 bash bigrun/trainpy.sh model/train_hn.py ARGS...
#   BR_NGPU unset / 1 -> exactly "$PY SCRIPT ARGS" (no torchrun, same behaviour as before)
#   BR_NGPU = N > 1   -> torchrun --standalone --nproc_per_node=N (single node, DDP; see model/ddp_util.py). --batch stays the GLOBAL
#                        batch. torchrun turns any rank's non-zero exit into its own rc 1, so the real rc is read back from
#                        OUT/exit.txt (rank 0 writes it: 0 done, 4 K4, 5 KC, 6 spend cap, 7 K3pre, 143 preempted) when it is newer
#                        than this launch.
# BR_TORCHRUN_ARGS: extra torchrun flags (e.g. --master-port). OMP_NUM_THREADS defaults to 4 per rank (torchrun would force 1).
set -u
PY=${PY:-python}; N=${BR_NGPU:-1}
[ "$N" -ge 1 ] 2>/dev/null || { echo "TRAINPY_FAIL BR_NGPU=$N"; exit 2; }
[ "$N" = 1 ] && exec $PY "$@"
OUT=""; prev=""; for x in "$@"; do [ "$prev" = "--out" ] && OUT=$x; prev=$x; done
STAMP=$(mktemp); trap 'rm -f $STAMP' EXIT
export OMP_NUM_THREADS=${OMP_NUM_THREADS:-4}
echo "TRAINPY torchrun nproc_per_node=$N $1"
$PY -m torch.distributed.run --standalone --nproc_per_node=$N --max-restarts=0 ${BR_TORCHRUN_ARGS:-} "$@"; RC=$?
if [ $RC != 0 ] && [ -n "$OUT" ] && [ -f "$OUT/exit.txt" ] && [ "$OUT/exit.txt" -nt "$STAMP" ]; then RC=$(tr -dc 0-9 < "$OUT/exit.txt"); RC=${RC:-1}; fi
exit $RC
