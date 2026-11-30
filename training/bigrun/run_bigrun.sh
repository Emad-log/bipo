#!/bin/bash
# BIG RUN pipeline (fixes 2026-11-05). Used for the released 1B run (Nov 2026); CPU smoke: BR_CPU=1 BR_SIZE=tiny.
# 2026-11-05 fixes: dropout 0.1 default (BR_DROPOUT; B used to crash at > 0), BR_POS=2d|1d for B
# (2d = default, the LABELED 2D-aware variant every B number so far used), caption-gain gate on ANY front incl. a copied BR_FRONT,
# off-box checkpoint sync to $CKPT_URI every BR_SYNC_EVERY_S (default daily), checkpoint pick on samples (BR_PICK=r1), CC3M val slice,
# spend cap (MAX_USD + BR_RATE: checkpoint, sync and stop; never touches the instance).
# Arm B (H-Net enc/dec, fixed 12-byte chunks) scaled to ~300M params, trained on COCO 2017 + CC3M, raw-byte caption->image stream
# (12,610 bytes: caption 128 + SEP + 8x8 thumb 192 + SEP + 64x64 RGB 12,288). Modeled on model/run_cocob.sh (the locked 86.9M B recipe)
# and model/run_p4x_pilot.sh (the 4x S1 front + LR 2.5e-4 / ga 8 recipe for the 1536-wide global).
#
# Stages (each skips if its output exists, so re-running resumes):
#   0  COCO 2017 download + pack (full train set)            -> $BR_DATA/coco
#   0b CC3M shards -> COCO+CC3M mix store (BR_CC3M=1)        -> $BR_DATA/mix      (~2.1M rows, ~33 GB uint8; the trainer puts it ON THE GPU)
#   0c thumbdiag pack (caption -> 8x8 thumb data for S1)     -> $BR_DATA/thumbdiag
#   0d evalsets: 64 val_monitor captions (cfg 3 / 6) and the first BR_EVAL_N test captions (final eval)
#   1  S1 front: copy BR_FRONT if given, else train caption->thumb S1 (train_hb_thumbdiag)
#   1b caption gate on THAT front (copied or trained): S1 thumb gain vs shuffled >= 8 bits (p4x_rules k3s1). Fails -> PIPE_STOP K3
#   2  warm B: S1 front + seeded random image path (hn_warm asserts front logits match and init image bits ~8.0)
#   2b caption gate on warm B: caption vs EMPTY caption (and vs shuffled) val bits on N COCO val_monitor images (model/caption_gate.py)
#   3  smoke at the REAL batch (2 steps + eval + 4-caption sample, peak MEM); OOM -> retry once with grad-accum x2
#   4  3 x 15-step bench -> img/s, peak mem -> bigrun_cost.py projection.  BR_STAGE=bench (DEFAULT) STOPS HERE.
#   5  BR_STAGE=full: train to BR_IMAGES (cosine), BR_EVALS evals, ckpt-latest every BR_SAVE_EVERY steps, resumable
#   6  final samples: BR_EVAL_N test captions x cfg {3,6} x seeds {1234,5678}
#   7  CLIP R@1/R@5 (cfg 6 vs cfg 3, paired bootstrap) + FID (64px, vs real test images)
# Lines to watch: "PIPE ...", "PIPE_STOP ...", "PIPE_FAIL ...", "PIPE_BENCH_DONE", "PIPE_ALL_DONE".
# This script never rents or pays for anything, and never stops/destroys an instance. Its only upload is the checkpoint sync to
# $CKPT_URI (if set). Run it on a GPU box you already have (see README.md).
set -u
HERE=$(cd "$(dirname "$0")" && pwd); RC=${BR_ROOT:-$(dirname "$HERE")}
RO=${BR_OUT:?set BR_OUT (run output dir, e.g. \$RUN_DIR/bigrun-b300-s17)}; DATA=${BR_DATA:?set BR_DATA (data dir, e.g. \$DATA_DIR)}
BPDG=${BR_BPD_GUARD:-}; unset BR_BPD_GUARD   # 2026-11-22: the bpd guard applies to the long run (stage 5) only, never to smoke/bench
PY=${PY:-python}; CPU=${BR_CPU:-0}; SIZE=${BR_SIZE:-b300}; ARCHN=${BR_ARCH:-hnet-fixed}; SEED=${BR_SEED:-17}; STAGE=${BR_STAGE:-bench}
COCO=$DATA/coco; MIX=$DATA/mix; TDD=$DATA/thumbdiag; ZD=${BR_COCO_ZIPS:-$DATA/coco-zips}; COCO_URL=${BR_COCO_URL:-http://images.cocodataset.org}
mkdir -p $RO/samples $RO/bench $RO/eval; rm -f $RO/STOP_SPEND $RO/STOP_PROJ; echo $$ > $RO/pipeline.pid; cd $RC; export BYTE_RES=64
DROP=${BR_DROPOUT:-0.1}; POS=${BR_POS:-2d}; SYNC_EVERY=${BR_SYNC_EVERY_S:-86400}
# 2026-11-10 multi-GPU: BR_NGPU=N (default 1) runs the smoke, bench and training stages with torchrun on N GPUs of this VM (DDP, single
# node; bigrun/trainpy.sh). --batch stays the GLOBAL batch (64, or BR_BATCH), so LR / schedule / images match 1 GPU. The spend cap
# counts all N GPUs (BR_RATE stays $/GPU-hour; spend.py and the trainer use BR_RATE x N). Data prep, S1, gates and final sampling still
# use one GPU while the others sit idle but billed: prepare data / the S1 front on a 1-GPU VM first when you can.
NGPU=${BR_NGPU:-1}; [ "$NGPU" -ge 1 ] 2>/dev/null || { echo "PIPE_FAIL BR_NGPU=$NGPU (need an integer >= 1)"; exit 1; }
export BR_NGPU=$NGPU; TRN="env PY=$PY bash $HERE/trainpy.sh"
# review note: GPU-only wall-clock limits on the stages the train.log watchdog does not cover (a hang there bills until MAX_USD).
# timeout ends the stage -> PIPE_FAIL -> the guard does not restart a FAIL -> the driver mirrors and stops the VM. Generous on purpose.
TO() { [ "$CPU" = 1 ] && return 0; echo "timeout -k 60 $1"; }
echo "PIPE start $(date -u +%FT%TZ) size=$SIZE arch=$ARCHN pos=$POS dropout=$DROP seed=$SEED stage=$STAGE cpu=$CPU ngpu=$NGPU"
# ---- spend ledger (bigrun/spend.py) + ticker; off-box sync helper
export BR_RATE=${BR_RATE:-}; [ -n "${BR_MAX_USD:-}" ] && [ -z "${MAX_USD:-}" ] && export MAX_USD=$BR_MAX_USD
SID=$($PY $HERE/spend.py start $RO) || { echo "PIPE_FAIL spend ledger"; exit 1; }
export BR_SPEND_DIR=$RO BR_SPEND_SID=$SID
( while sleep 60; do $PY $HERE/spend.py tick $RO $SID; done ) > /dev/null 2>&1 & TICK=$!
SYNCER=""
killtree() { local c; for c in $(pgrep -P $1 2>/dev/null); do killtree $c; done; kill $1 2>/dev/null; }
FPID=""   # 2026-11-24: background front chain (S1 + gates) while the web data packs; killed if this script exits first
cleanup() { $PY $HERE/spend.py tick $RO $SID 2>/dev/null; kill $TICK $SYNCER 2>/dev/null; [ -n "$FPID" ] && killtree $FPID; [ -n "${MPID:-}" ] && kill -0 $MPID 2>/dev/null && killtree $MPID; }
trap cleanup EXIT
sync_now() { bash $HERE/ckpt_sync.sh $RO 2>&1 | tee -a $RO/sync.log | grep '^PIPE' | tail -2; }
fail() { echo "PIPE_FAIL $1 $(tail -c 800 $2 2>/dev/null | tr '\n' ' ')"; [ -d $RO/train ] && sync_now; exit 1; }
stop() { local rc=3; [ "$1" = SPEND ] && rc=6; echo "$1 $2" > $RO/STOP_$1; echo "PIPE_STOP $1 $2"; exit $rc; }
spend_gate() {   # $1 = stage about to start, $2 = its estimated USD (0 = unknown). Over the cap -> sync + PIPE_STOP SPEND
  local L; L=$($PY $HERE/spend.py check $RO ${2:-0}); local R=$?
  echo "PIPE spend before $1: $L"
  [ $R = 3 ] && { sync_now; stop SPEND "before $1: $L. Raise MAX_USD (after review) and re-launch to continue; finished stages are kept."; }
  return 0
}
gate() {   # $1 = gate name, $2 = rc, $3 = message. GPU: stop. CPU smoke: report only (toy data has no caption signal) unless BR_FRONT_GATE=force
  [ "$2" = 0 ] && return 0
  if [ "${BR_FRONT_GATE:-on}" = off ]; then echo "PIPE_WARN $1 gate FAILED but BR_FRONT_GATE=off (logged override): $3"; return 0; fi
  [ "${BR_FRONT_GATE:-on}" = force ] && stop $1 "$3"
  if [ "$CPU" = 1 ]; then echo "PIPE_WARN $1 gate failed on CPU toy data (report only): $3"; return 0; fi
  if [ -f $RO/RANDOM_FRONT ]; then echo "PIPE_WARN $1 gate failed on a RANDOM front (speed bench only, expected): $3"; return 0; fi
  stop $1 "$3"
}
if [ -n "${MAX_USD:-}" ] && [ -z "$BR_RATE" ]; then echo "PIPE_FAIL MAX_USD is set but BR_RATE (\$/GPU-hour) is not: the cap needs both"; exit 1; fi
if [ -z "${MAX_USD:-}" ]; then
  if [ "$CPU" != 1 ] && [ "$STAGE" = full ] && [ "${BR_NO_SPEND_CAP:-0}" != 1 ]; then
    echo "PIPE_FAIL BR_STAGE=full on GPU needs MAX_USD + BR_RATE (spend cap). Set BR_NO_SPEND_CAP=1 to run uncapped (not recommended)"; exit 1; fi
  echo "PIPE_WARN no spend cap (MAX_USD unset)"
else echo "PIPE spend cap MAX_USD=$MAX_USD at BR_RATE=$BR_RATE/GPU-h x $NGPU GPU = \$$($PY $HERE/spend.py rate $RO)/h, prior BR_SPENT_USD=${BR_SPENT_USD:-0}, session $SID"; fi
if [ "$NGPU" -gt 1 ] && [ "$CPU" != 1 ] && [ "$STAGE" != prep ]; then
  NV=$(nvidia-smi -L 2>/dev/null | wc -l); [ "$NV" -ge "$NGPU" ] || { echo "PIPE_FAIL BR_NGPU=$NGPU but nvidia-smi lists $NV GPUs"; exit 1; }
  [ "$NV" -gt "$NGPU" ] && echo "PIPE_WARN this VM has $NV GPUs, BR_NGPU=$NGPU: the spend cap counts $NGPU (set BR_NGPU=$NV if all are billed)"
  echo "PIPE_WARN BR_NGPU=$NGPU: data prep, S1, gates and final sampling run on 1 GPU while $((NGPU - 1)) idle GPUs are billed"
fi
if [ -z "${CKPT_URI:-}" ]; then   # 2026-11-06: required for a GPU full run (a lost box = a lost run); bench / CPU smoke only warn
  if [ "$CPU" != 1 ] && [ "$STAGE" = full ] && [ "${BR_NO_CKPT_SYNC:-0}" != 1 ]; then
    echo "PIPE_FAIL BR_STAGE=full on GPU needs CKPT_URI (off-box checkpoint sync). Set BR_NO_CKPT_SYNC=1 to run without one (not recommended)"; exit 1; fi
  echo "PIPE_WARN CKPT_URI unset: checkpoints stay on this box only (set CKPT_URI to sync every ${SYNC_EVERY}s)"
fi

# ---- size presets. MBJ = the S1 front (HybridByte) shape; its d_global/n_global/h_global MUST equal the B global (hn_warm copies it).
# (bp* / gm768 / g1b / g1bd: FMBJ = the S1 front's shape and MBJ = the trained model; 2026-11-24 D: for g1bd / tinyg1bd MBJ is a HybridBlock, patch 48)
FMBJ=""
case $SIZE in
  b300) # 300.17M (measured on meta device). Needs its OWN S1 front (no existing front has 10 layers at 1536).
    MBJ='{"d_global":1536,"n_global":10,"h_global":24,"d_local":512,"n_local":4,"h_local":8,"patch":12}'
    HNJ='{"d_global":1536,"n_global":10,"h_global":24,"d_out":512,"h_out":8}'; LR=2.5e-4; GA=8; S1GA=4 ;;
  b350) # 350.21M. Same global as the p4x 4x S1 front (1536x12 h24): pass that front as BR_FRONT to skip S1.
    MBJ='{"d_global":1536,"n_global":12,"h_global":24,"d_local":512,"n_local":4,"h_local":8,"patch":12}'
    HNJ='{"d_global":1536,"n_global":12,"h_global":24}'; LR=2.5e-4; GA=8; S1GA=4 ;;
  b87)  # the locked 86.87M B (control / small size for a scaling pair). Front = hb-s1-ema.pt (BR_FRONT).
    MBJ='{"d_global":960,"n_global":7,"h_global":15,"d_local":384,"n_local":4,"h_local":6,"patch":12}'
    HNJ='{}'; LR=4e-4; GA=4; S1GA=1 ;;
  # 2026-11-21 bigpatch: arm A (BR_ARCH=hybrid) with a BIGGER LOCAL byte decoder on c3's exact 960x7 global. FMBJ = the S1 front's own
  # shape (= b87, so hb-s1-ema.pt is reused unchanged and the front gate / gain is identical to c3); MBJ = the trained model. Only the
  # randomly initialised image path (g2l, local decoder, lm_head) changes size. Analytic train FLOPs per image vs b87 (tools/size_table.py):
  #   bp512 1.73x (104.7M)  bp640 2.35x (116.7M)  bp768 3.11x (131.0M)  bp768x8 3.94x (145.1M)  bp1152 11.9x (284.2M, bench only)
  bp512|bp640|bp768|bp768x8|bp1152)
    [ "$ARCHN" = hybrid ] || { echo "PIPE_FAIL BR_SIZE=$SIZE is arm A only (set BR_ARCH=hybrid)"; exit 1; }
    FMBJ='{"d_global":960,"n_global":7,"h_global":15,"d_local":384,"n_local":4,"h_local":6,"patch":12}'
    case $SIZE in
      bp512) MBJ='{"d_global":960,"n_global":7,"h_global":15,"d_local":512,"n_local":6,"h_local":8,"patch":12}' ;;
      bp640) MBJ='{"d_global":960,"n_global":7,"h_global":15,"d_local":640,"n_local":6,"h_local":10,"patch":12}' ;;
      bp768) MBJ='{"d_global":960,"n_global":7,"h_global":15,"d_local":768,"n_local":6,"h_local":12,"patch":12}' ;;
      bp768x8) MBJ='{"d_global":960,"n_global":7,"h_global":15,"d_local":768,"n_local":8,"h_local":12,"patch":12}' ;;
      bp1152) MBJ='{"d_global":960,"n_global":7,"h_global":15,"d_local":1152,"n_local":12,"h_local":18,"patch":12}' ;;
    esac
    HNJ='{}'; LR=4e-4; GA=4; S1GA=1 ;;
  gm768) # 2026-11-21 "M" (~400M): b350's 1536x12 global + bp768's 768x6 local. Front shape = b350's (1536x12, local 512x4): needs a NEW
    # 1536-wide S1 front (none on disk); until one exists, bench only with BR_RANDOM_FRONT=1. LR / GA as b350.
    [ "$ARCHN" = hybrid ] || { echo "PIPE_FAIL BR_SIZE=$SIZE is arm A only (set BR_ARCH=hybrid)"; exit 1; }
    FMBJ='{"d_global":1536,"n_global":12,"h_global":24,"d_local":512,"n_local":4,"h_local":8,"patch":12}'
    MBJ='{"d_global":1536,"n_global":12,"h_global":24,"d_local":768,"n_local":6,"h_local":12,"patch":12}'
    HNJ='{}'; LR=2.5e-4; GA=8; S1GA=4 ;;
  # 2026-11-24 1B run: "g1b" = 2016x19 global (21 heads of 96; 2048 is impossible: MegaByte needs d_global % 12 == 0) + M's 768x6
  # local = 992.0M params (tools/size_table_1b.py, meta device), 1.81x M's train FLOPs/img. Front (S1) shape = same global + b350-style
  # 512x4 local (956.0M). Its S1 is trained IN the main run (BR_OVERLAP_S1=1: torchrun on all GPUs while the CPUs pack the web data).
  # LR 2e-4 (M's 2.5e-4 x ~1536/2016^0.8, pre-registered with the early bpd guard, the 1B plan), micro 8 = batch 64 / GA 8 (M's).
  g1b)
    [ "$ARCHN" = hybrid ] || { echo "PIPE_FAIL BR_SIZE=$SIZE is arm A only (set BR_ARCH=hybrid)"; exit 1; }
    FMBJ='{"d_global":2016,"n_global":19,"h_global":21,"d_local":512,"n_local":4,"h_local":8,"patch":12}'
    MBJ='{"d_global":2016,"n_global":19,"h_global":21,"d_local":768,"n_local":6,"h_local":12,"patch":12}'
    HNJ='{}'; LR=2e-4; GA=8; S1GA=1 ;;
  tinyg1b) # CPU smoke only: the g1b layout in miniature (global-heavy front != model local, 12 | d_global)
    FMBJ='{"d_global":96,"n_global":3,"h_global":2,"d_local":32,"n_local":1,"h_local":2,"patch":12}'
    MBJ='{"d_global":96,"n_global":3,"h_global":2,"d_local":48,"n_local":2,"h_local":2,"patch":12}'
    [ "$ARCHN" = hybrid ] || { echo "PIPE_FAIL BR_SIZE=$SIZE is arm A only (set BR_ARCH=hybrid)"; exit 1; }
    HNJ='{}'; LR=4e-4; GA=1; S1GA=1 ;;
  # 2026-11-24 D: "g1bd" = design D of the 1B run (pilot-d-1124 PASS at b87 scale: 2.82x img/s, same bpd at 1.73x less GPU). Arch hybblk
  # (model/hybrid_block.py): g1b's 2016x19 h21 global over 322 front bytes + 256 patches of 48 bytes (4x4-pixel blocks) = 578 positions
  # (g1b: 1,348) + a TINY 384x2 h6 local. 0.58x M's train FLOPs/img (g1b 1.81x; tools/size_table_1b.py). FMBJ = g1b's S1 front shape
  # EXACTLY (a HybridByte, patch 12): the S1 stage, the front gate and the K3pre reference are g1b's, unchanged. hn_warm --arch hybblk
  # copies the front (f_emb, f_head, g_blocks, g_norm, g_pos rows 0..321) and draws the image path from the seed. 2016 = 48 x 42.
  # LR / GA / S1GA as g1b (same global; NOT re-tuned for D: the pilot ran c3's 4e-4 at 960 wide for both arms).
  g1bd)
    [ "$ARCHN" = hybblk ] || { echo "PIPE_FAIL BR_SIZE=$SIZE is design D only (set BR_ARCH=hybblk)"; exit 1; }
    FMBJ='{"d_global":2016,"n_global":19,"h_global":21,"d_local":512,"n_local":4,"h_local":8,"patch":12}'
    MBJ='{"d_global":2016,"n_global":19,"h_global":21,"d_local":384,"n_local":2,"h_local":6,"patch":48}'
    HNJ='{}'; LR=2e-4; GA=8; S1GA=1 ;;
  tinyg1bd) # CPU smoke only: g1bd in miniature (tinyg1b's front: 12 | d_global; the model: 48 | d_global, 2 local layers, front local != model local)
    FMBJ='{"d_global":96,"n_global":3,"h_global":2,"d_local":32,"n_local":1,"h_local":2,"patch":12}'
    MBJ='{"d_global":96,"n_global":3,"h_global":2,"d_local":32,"n_local":2,"h_local":2,"patch":48}'
    [ "$ARCHN" = hybblk ] || { echo "PIPE_FAIL BR_SIZE=$SIZE is design D only (set BR_ARCH=hybblk)"; exit 1; }
    HNJ='{}'; LR=4e-4; GA=1; S1GA=1 ;;
  tinybp) # CPU smoke only: tiny front, bigger tiny local (tests the FMBJ != MBJ path)
    FMBJ='{"d_global":96,"n_global":2,"h_global":2,"d_local":32,"n_local":1,"h_local":2,"patch":12}'
    MBJ='{"d_global":96,"n_global":2,"h_global":2,"d_local":48,"n_local":2,"h_local":2,"patch":12}'
    [ "$ARCHN" = hybrid ] || { echo "PIPE_FAIL BR_SIZE=$SIZE is arm A only (set BR_ARCH=hybrid)"; exit 1; }
    HNJ='{}'; LR=4e-4; GA=1; S1GA=1 ;;
  tiny) # CPU smoke only
    MBJ='{"d_global":96,"n_global":2,"h_global":2,"d_local":32,"n_local":1,"h_local":2,"patch":12}'
    HNJ='{"d_global":96,"n_global":2,"h_global":2,"d_out":32,"n_enc":1,"n_dec":1,"h_out":2}'; LR=4e-4; GA=1; S1GA=1 ;;
  *) echo "PIPE_FAIL unknown BR_SIZE $SIZE"; exit 1 ;;
esac
FMBJ=${FMBJ:-$MBJ}   # front shape (differs from MBJ only for the bp* / tinybp sizes: bigger local decoder, same global)
LR=${BR_LR:-$LR}; GA=$(cat $RO/ga.txt 2>/dev/null || echo ${BR_GA:-$GA}); ALPHA=${BR_ALPHA:-0.3}
case $POS in   # B positions. 2d = row/col/channel (LABELED 2D-aware ablation, every B result so far); 1d = generic, mirrors arm A
  2d) ;;
  1d) [ "${ARCHN#hnet}" != "$ARCHN" ] || { echo "PIPE_FAIL BR_POS=1d is for the hnet arms only"; exit 1; }
      HNJ=$(python3 -c "import json,sys; d=json.loads(sys.argv[1]); d['pos']='1d'; print(json.dumps(d,separators=(',',':')))" "$HNJ") ;;
  *) echo "PIPE_FAIL unknown BR_POS $POS (2d|1d)"; exit 1 ;;
esac
case $ARCHN in
  hnet-fixed|hnet-learned) ARCH="--arch $ARCHN --hn $(printf %q "$HNJ") --hn-alpha $ALPHA" ;;
  hybrid|hybblk) # arm A control (HybridByte, the pre-H-Net model): same global as B, MegaByte-style 12-byte local decoder, 1D positions only.
    # 2026-11-24 D: hybblk (HybridBlock) takes the same --mb-* flags (--mb-patch 48 comes from the preset) and exists for the D sizes only:
    # with a patch-12 MBJ the model's own assert would fire only at the warm start, after S1 (~1.5 h of 8 GPUs).
    [ "$ARCHN" != hybblk ] || [ "$SIZE" = g1bd ] || [ "$SIZE" = tinyg1bd ] || { echo "PIPE_FAIL BR_ARCH=hybblk needs a design-D size (BR_SIZE=g1bd | tinyg1bd), got $SIZE"; exit 1; }
    ARCH=$(python3 -c "import json,sys;m=json.loads(sys.argv[1]);print(' '.join(['--arch '+sys.argv[2]]+[f'--mb-{k} {m[v]}' for k,v in (('dg','d_global'),('ng','n_global'),('hg','h_global'),('dl','d_local'),('nl','n_local'),('hl','h_local'),('patch','patch'))]))" "$MBJ" "$ARCHN")
    [ "$POS" = 2d ] || { echo "PIPE_FAIL BR_POS applies to the hnet arms only (arm A is 1D already)"; exit 1; } ;;
  *) echo "PIPE_FAIL unknown BR_ARCH $ARCHN (hnet-fixed | hnet-learned | hybrid | hybblk)"; exit 1 ;;
esac
FLAT="--d-model 512 --n-layers 10 --n-heads 8"   # flat-arm flags, ignored by the hnet arms but parsed (same as run_cocob.sh)
if [ "$CPU" = 1 ]; then
  DEV="--device cpu"; BATCH=2; GA=1; EBS=1; VI=2; EN=2; SMN=1; ROWS="--rows 2"; SMIM=4; BN=2; BW=1; WU=2; K4W=2; LOGE=2
  IMAGES=${BR_IMAGES:-40}; HALT=${BR_HALT_IMAGES:-12}; EVS=${BR_EVALS:-4}; SVE=${BR_SAVE_EVERY:-3}; EVN=${BR_EVAL_N:-2}; S1STEPS=${BR_S1_STEPS:-4}; S1B=4
  LIM=0; CCSH=${BR_CC3M_SHARDS:-2}; NREAL=${BR_FID_REAL:-8}; CGN=4; CCV=2
else
  DEV=""; BATCH=${BR_BATCH:-64}; EBS=8; VI=128; EN=64; SMN=4; ROWS="--rows ${BR_EVAL_ROWS:-256}"; SMIM=512; BN=15; BW=5; WU=${BR_WARMUP:-2000}; K4W=1000; LOGE=50
  # 2026-11-24 D / review note: g1bd's bench is ~11 steps/s, so 15 steps is ~1.5 s. 100 steps (~9 s) is a stabler go/stop decision.
  [ "$SIZE" = g1bd ] && BN=${BR_BENCH_STEPS:-100}
  IMAGES=${BR_IMAGES:-20000000}; HALT=${BR_HALT_IMAGES:-$IMAGES}; EVS=${BR_EVALS:-20}; SVE=${BR_SAVE_EVERY:-2000}; EVN=${BR_EVAL_N:-1000}
  S1STEPS=${BR_S1_STEPS:-12000}; S1B=256; LIM=${BR_COCO_LIMIT:-0}; CCSH=${BR_CC3M_SHARDS:-400}; NREAL=${BR_FID_REAL:-4000}; CGN=256; CCV=128
fi
# 2026-11-24: BR_EVAL_SAMPLES = guided samples per MID-RUN eval (default the preset's EN). With BR_PICK=bpd they
# are monitoring only: the checkpoint pick is on bits/dim, K3pre / bpd guard are teacher-forced, and the final eval (stage 6/7) is
# separate and unchanged. Refused with BR_PICK=r1 (r1 picks on these samples).
if [ -n "${BR_EVAL_SAMPLES:-}" ]; then
  [ "${BR_PICK:-r1}" = bpd ] || { echo "PIPE_FAIL BR_EVAL_SAMPLES needs BR_PICK=bpd (r1 picks the checkpoint on these samples)"; exit 1; }
  EN=$BR_EVAL_SAMPLES
fi
echo "PIPE mid-run eval samples $EN per eval (pick ${BR_PICK:-r1})"
SDPA=$(cat $RO/sdpa.txt 2>/dev/null || echo cudnn)
# 2026-11-14: cudnn SDPA with an attn_mask raises "Invalid backend" on B200 + torch 2.11 (cloud test). A ~10 s probe of the same
# attention calls decides up front whether the smoke even tries cudnn (it used to load data + model and fail first).
SDPA_TRY="cudnn auto"
# 2026-11-24 D / review note: the pilot trained with --sdpa auto. D's global is 578 positions (M/g1b is 1,348, which often
# fell back to auto); lock auto for g1bd unless BR_SDPA_TRY is set, so the long run matches the pilot.
{ [ "$SIZE" = g1bd ] || [ "$SIZE" = tinyg1bd ]; } && SDPA_TRY=${BR_SDPA_TRY:-auto}
if [ "$CPU" != 1 ] && [ "$STAGE" != prep ] && [ ! -f $RO/sdpa.txt ]; then
  PR=$($PY model/sdpa_probe.py 2>$RO/sdpa-probe.log | tail -1)
  [ "$PR" = auto ] && { SDPA_TRY="auto"; touch $RO/sdpa-nocudnn; echo "PIPE sdpa probe: cudnn fails here ($(tail -1 $RO/sdpa-probe.log | cut -c1-160)), smoke uses auto without cudnn"; }
fi
# 2026-11-28 (first 8x B300 run died in S1): "auto" and torch's defaults still try cuDNN SDPA first, which has no sm_103 plan on torch 2.11+cu128
# (and a cuDNN failure can segfault the process). The probe's verdict persists in the run dir (relayed, so a preemption restore keeps it);
# BYTE_NO_CUDNN_SDPA=1 makes gpt_byte / set_sdpa drop cuDNN for every stage (S1, smoke, S2, evals). BR_NO_CUDNN_SDPA=1 forces it.
if [ -f $RO/sdpa-nocudnn ] || [ "${BR_NO_CUDNN_SDPA:-0}" = 1 ]; then export BYTE_NO_CUDNN_SDPA=1; echo "PIPE sdpa: cuDNN SDPA disabled (flash/efficient/math)"; fi
CMP=--no-compile   # 2026-11-06: BR_COMPILE=1 compiles hnet-fixed (B) and hybrid (A); hnet-learned never (forward side effect). 2026-11-24 D: hybblk compiles too (the pilot trained it compiled, eager == compiled checked there)
if [ "${BR_COMPILE:-0}" = 1 ]; then
  [ "$ARCHN" = hnet-learned ] && { echo "PIPE_FAIL BR_COMPILE=1 is not allowed for hnet-learned"; exit 1; }
  CMP=--compile; echo "PIPE compile ON (torch.compile; img/s is only comparable to other compiled runs)"
fi
# 2026-11-24 1B run: BR_HOST_STORE=1 -> train store in host RAM (memmap + pinned staging, not on the GPU); BR_COCO_FRAC=F -> COCO rows
# upweighted to F of every epoch (eval is COCO; CC12M dilutes it to ~1%). Both are train-time flags only (data order, not the model).
HOSTF=""; [ "${BR_HOST_STORE:-0}" = 1 ] && HOSTF="--host-store"; [ -n "${BR_COCO_FRAC:-}" ] && HOSTF="$HOSTF --coco-frac $BR_COCO_FRAC"
base() { echo "--batch $BATCH $HOSTF --grad-accum $GA $DEV --sdpa $SDPA $CMP --thumb 8 --thumb-weight 4 --caption-weight 1.0 --cap-drop 0.12 --min-lr-frac 0.1 --probe-images 0 --val-images $VI --eval-bs $EBS --stop-rule-frac 2 --thumb-stop-frac 2 --no-overfit-stop --no-final-eval --no-gif $FLAT --pick ${BR_PICK:-r1} --pick-seeds ${BR_PICK_SEEDS:-1234,5678} --cc3m-val ${BR_CC3M_VAL_N:-$CCV}"; }

# ---- 0. COCO 2017 (full train set unless BR_COCO_LIMIT)
if [ ! -f $COCO/manifest.json ]; then
  mkdir -p $ZD
  for z in zips/train2017.zip zips/val2017.zip annotations/annotations_trainval2017.zip; do
    f=$ZD/$(basename $z); [ -s $f ] && continue
    curl -sSfL --retry 3 -o $f.partial $COCO_URL/$z > $RO/coco-dl.log 2>&1 && mv $f.partial $f || fail "coco download $z" $RO/coco-dl.log
  done
  [ -d $ZD/annotations ] || (cd $ZD && $PY -c "import zipfile; zipfile.ZipFile('annotations_trainval2017.zip').extractall('.')") || fail "ann unzip" /dev/null
  W=${BR_WORKERS:-$(( $(nproc) > 2 ? $(nproc) - 1 : 1 ))}
  $PY data/coco64.py pack --train-zip $ZD/train2017.zip --val-zip $ZD/val2017.zip --ann-dir $ZD/annotations --out $COCO --limit $LIM \
     --workers $W > $RO/coco-pack.log 2>&1 || { rm -rf $COCO; fail "coco pack" $RO/coco-pack.log; }
  $PY data/coco64.py verify $COCO >> $RO/coco-pack.log 2>&1 || fail "coco verify" $RO/coco-pack.log
fi
echo "PIPE coco ok $(tr -d '\n ' < $COCO/manifest.json | head -c 200)"
SMEN=$SMN; SMEV=mon; [ "$CPU" = 1 ] || [ -z "${BR_SMOKE_N:-}" ] || { SMN=$BR_SMOKE_N; SMEV=final; }   # (GPU only; the trainer smoke eval keeps its small n, the standalone sampler runs SMN captions of the final evalset) 2026-11-24 (review note:): the 1B run smokes the sampler at its full row budget before any training
# ---- 0b. COCO + CC3M mix (train rows = COCO train first, then CC3M; val/test = COCO's, unchanged)
TRAIN=$COCO
mix_stage() {
if [ "${BR_WEB:-0}" = 1 ]; then   # 2026-11-24 1B run: COCO + CC3M (all 576 shards) + CC12M (2,176) via model/prep_web.py (on THIS VM)
  if [ ! -f $MIX/manifest.json ]; then
    W=${BR_WORKERS:-$(( $(nproc) > 2 ? $(nproc) - 2 : 1 ))}
    [ "${BR_OVERLAP_S1:-0}" = 1 ] && W=$(( W > 2 * NGPU + 4 ? W - 2 * NGPU - 2 : W ))   # leave cores for the S1 ranks
    # BR_WEB_SOURCES (optional, 2026-11-24): prep_web.py --sources (preset names, a JSON list, or a .json file); unset = CC3M + CC12M
    echo "PIPE web prep start $(date -u +%FT%TZ) workers $W sources ${BR_WEB_SOURCES:-cc3m ${BR_CC3M_SHARDS:-576} + cc12m ${BR_CC12M_SHARDS:-2176}} captions ${BR_LONG_CAPTIONS:-drop}" | cut -c1-400
    # 2026-11-24 D: a replacement VM re-packs; reuse the relayed layout so N and row slots match the saved permutation.
    mkdir -p $DATA/web-tmp
    [ -f $RO/web-layout.json ] && cp -f $RO/web-layout.json $DATA/web-tmp/layout.json
    nice -n 5 $PY model/prep_web.py --coco $COCO --out $MIX --tmp $DATA/web-tmp --cc3m-shards ${BR_CC3M_SHARDS:-576} --cc12m-shards ${BR_CC12M_SHARDS:-2176} \
      ${BR_WEB_SOURCES:+--sources "$BR_WEB_SOURCES"} --workers $W --val-rows ${BR_CC3M_VAL_ROWS:-1024} --long-captions ${BR_LONG_CAPTIONS:-drop} ${BR_WEB_EXTRA:-} > $RO/web.log 2>&1 || fail "web prep" $RO/web.log
    [ -f $DATA/web-tmp/layout.json ] && cp -f $DATA/web-tmp/layout.json $RO/web-layout.json && cp -f $DATA/web-tmp/layout.json $DATA/web-layout.json
    if [ -f $MIX/manifest.json ]; then
      if [ -f $RO/web-manifest.json ]; then
        # 2026-11-24 D / review note: a replacement VM must rematerialise the same train N the checkpoint's permutation uses
        $PY - $RO/web-manifest.json $MIX/manifest.json <<'PYC' || fail "web remanifest N mismatch (relayed layout vs this pack)" /dev/null
import json, sys
a, b = json.load(open(sys.argv[1])), json.load(open(sys.argv[2]))
def rows(m):
    x = m.get("mix") or m
    return x.get("train_rows") or (m.get("counts") or {}).get("train")
ra, rb = rows(a), rows(b)
print(f"PIPE remanifest relayed_train_rows={ra} packed_train_rows={rb}", flush=True)
raise SystemExit(0 if ra == rb and ra is not None else 1)
PYC
      fi
      cp -f $MIX/manifest.json $RO/web-manifest.json
    fi
    rm -rf $DATA/web-tmp
  fi
  TRAIN=$MIX
  echo "PIPE mix ok $($PY -c "import json;m=json.load(open('$MIX/manifest.json'));x=m['mix'];print(m.get('counts'),'coco',x['coco_train_rows'],{k[:-5]:v for k,v in x.items() if k.endswith('_rows') and k not in ('coco_train_rows','slot_rows','train_rows','val_rows')},'dropped',json.dumps(x.get('dropped'))[:300])")"
  return 0
fi
if [ "${BR_CC3M:-1}" = 1 ]; then
  if [ ! -f $MIX/manifest.json ]; then
    W=${BR_WORKERS:-$(( $(nproc) > 2 ? $(nproc) - 1 : 1 ))}
    $PY model/prep_cc3m.py --coco $COCO --out $MIX --tmp $DATA/cc3m-tmp --shards $CCSH --workers $W --cc3m-val ${BR_CC3M_VAL_ROWS:-1024} > $RO/cc3m.log 2>&1 || fail "cc3m prep" $RO/cc3m.log
    rm -rf $DATA/cc3m-tmp
  fi
  TRAIN=$MIX
  echo "PIPE mix ok $($PY -c "import json;m=json.load(open('$MIX/manifest.json'));print(m.get('counts'),m.get('mix',{}).get('cc3m_rows'))")"
fi
}
# ---- 0p. 2026-11-24: data prep on a cheap CPU VM BEFORE the GPU VM exists.
#   BR_STAGE=prep: COCO + web pack + thumbdiag into $DATA (a standalone data disk), then STORE-OK.json and exit. No GPU is touched
#   (no sdpa probe, no nvidia-smi, no S1). Resumable: prep_web skips finished shards, so a preempted CPU VM just runs it again.
#   GPU VM: if $DATA/STORE-OK.json exists (the disk is attached), the store is checked against it and the pack is skipped. A GPU VM
#   without the disk (another region) re-packs from the relayed web-layout.json exactly as before (same N, checked below).
STORE_OK=$DATA/STORE-OK.json
store_sum() { $PY - "$COCO" "$MIX" "$DATA" "${BR_WEB:-0}" <<'PYS'
import hashlib, json, sys
from pathlib import Path
coco, mix, data, web = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3]), sys.argv[4] == "1"
h = lambda p: hashlib.sha256(p.read_bytes()).hexdigest() if p.exists() else None
m = json.loads((mix / "manifest.json").read_text()) if web and (mix / "manifest.json").exists() else {}
x = m.get("mix") or m
print(json.dumps({"coco_manifest_sha256": h(coco / "manifest.json"), "mix_manifest_sha256": h(mix / "manifest.json") if web else None,
                  "layout_sha256": h(data / "web-layout.json"), "thumbdiag_manifest_sha256": h(data / "thumbdiag" / "manifest.json"),
                  "train_rows": x.get("train_rows") or (m.get("counts") or {}).get("train"), "web": web}, sort_keys=True))
PYS
}
if [ "$STAGE" = prep ]; then
  mix_stage
  [ -f $TDD/manifest.json ] || $PY data/thumbdiag_pack.py $COCO $TDD > $RO/thumbdiag.log 2>&1 || fail thumbdiag $RO/thumbdiag.log
  if [ -f $STORE_OK ]; then
    [ "$(store_sum)" = "$($PY -c "import json,sys;d=json.load(open('$STORE_OK'));d.pop('created',None);d.pop('sources',None);print(json.dumps(d,sort_keys=True))")" ] \
      || fail "prep: STORE-OK.json does not match the store on this disk (delete it to re-check)" /dev/null
    echo "PIPE prep: store already complete ($(tr -d '\n ' < $STORE_OK | cut -c1-200))"
  else
    store_sum | $PY -c "import json,sys,time;d=json.load(sys.stdin);d['created']=time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime());d['sources']='${BR_WEB_SOURCES:-cc3m+cc12m}';json.dump(d,open('$STORE_OK.tmp','w'),indent=1)" \
      && mv $STORE_OK.tmp $STORE_OK || fail "prep: STORE-OK write" /dev/null
  fi
  [ -f $DATA/web-layout.json ] && cp -f $DATA/web-layout.json $RO/web-layout.json; [ -f $MIX/manifest.json ] && cp -f $MIX/manifest.json $RO/web-manifest.json
  cp -f $STORE_OK $RO/STORE-OK.json
  echo "PIPE_PREP_DONE $(date -u +%FT%TZ) rows $($PY -c "import json;print(json.load(open('$STORE_OK'))['train_rows'])")"; exit 0
fi
if [ -f $STORE_OK ]; then
  [ "$(store_sum)" = "$($PY -c "import json,sys;d=json.load(open('$STORE_OK'));d.pop('created',None);d.pop('sources',None);print(json.dumps(d,sort_keys=True))")" ] \
    || fail "prestaged store does not match its STORE-OK.json (damaged or partly written data disk): not training on it" /dev/null
  if [ "${BR_WEB:-0}" = 1 ]; then
    if [ -f $RO/web-manifest.json ]; then   # resume on a VM that already relayed a manifest: the permutation's N must match
      $PY -c "import json,sys;a=json.load(open('$RO/web-manifest.json'));b=json.load(open('$MIX/manifest.json'));r=lambda m:(m.get('mix') or m).get('train_rows');sys.exit(0 if r(a)==r(b) else 1)" \
        || fail "prestaged store train_rows differ from the relayed web-manifest.json" /dev/null
    fi
    [ -f $DATA/web-layout.json ] && cp -f $DATA/web-layout.json $RO/web-layout.json; cp -f $MIX/manifest.json $RO/web-manifest.json
  fi
  cp -f $STORE_OK $RO/STORE-OK.json
  echo "PIPE prestaged store ok: $(tr -d '\n ' < $STORE_OK | cut -c1-240) (pack skipped)"
fi
# 2026-11-24 70M (review): a prestaged store is on a network disk with a cold page cache (a local pack leaves it warm).
# Read the packed arrays once in the background (during S1 / gates / smoke) so the first training pass does not stall on disk reads.
# Only reads files: training is unchanged.
[ -f $STORE_OK ] && [ "$STAGE" != prep ] && { rm -f $RO/.cache-warm.done; ( nice -n 10 ionice -c3 cat $MIX/*.npy $COCO/*.npy > /dev/null 2>&1 && touch $RO/.cache-warm.done; echo "PIPE store page cache warmed $(date -u +%FT%TZ)" ) & }
# 2026-11-24 70M (review): record the torch build; a resume on a different build cannot be bitwise (set NB_PIN_TORCH)
TV=$($PY -c "import torch;print(torch.__version__)" 2>/dev/null || echo none)
if [ -f $RO/torch-version.txt ] && [ "$(cat $RO/torch-version.txt)" != "$TV" ]; then
  echo "PIPE_WARN torch changed since the run started ($(cat $RO/torch-version.txt) -> $TV): resume is not bitwise; pin NB_PIN_TORCH"
else echo "$TV" > $RO/torch-version.txt; fi
[ "${BR_OVERLAP_S1:-0}" = 1 ] || mix_stage
# ---- 0c. thumbdiag (S1 data, from COCO; same data the existing S1 fronts used)
[ -f $TDD/manifest.json ] || $PY data/thumbdiag_pack.py $COCO $TDD > $RO/thumbdiag.log 2>&1 || fail thumbdiag $RO/thumbdiag.log
# ---- 0d. evalsets
$PY - <<PY || fail "evalset" /dev/null
import json, numpy as np
c = json.load(open("$COCO/captions.json")); sp = np.load("$COCO/splits.npz")
def rows(ix): return [{"idx": int(i), "caption": c["val"][int(i)][0], "image_id": c["val_ids"][int(i)]} for i in ix]
mon = rows(sp["val_monitor"][:64]); te = rows(sp["test"][:$EVN])
for cfg in (3.0, 6.0):
    json.dump({"note": "bigrun monitor: first 64 val_monitor, caption 0", "seed": 1234, "cfg": cfg, "ab64": mon, "recall512": []},
              open(f"$RO/evalset-mon-cfg{int(cfg)}.json", "w"), indent=1)
    json.dump({"note": "bigrun final: first $EVN test images, caption 0", "seed": 1234, "cfg": cfg, "ab64": te, "recall512": []},
              open(f"$RO/evalset-final-cfg{int(cfg)}.json", "w"), indent=1)
print("EVALSET_OK", len(mon), len(te))
PY
# ---- 1. S1 front
FRONT=$RO/front.pt; WB=$RO/warm-B.pt   # (WB set here too: the front chain may run in a subshell)
front_chain() {
if [ ! -f $FRONT ]; then
  if [ -n "${BR_FRONT:-}" ]; then
    cp "$BR_FRONT" $FRONT.tmp && mv $FRONT.tmp $FRONT || fail "copy BR_FRONT ($BR_FRONT)" /dev/null   # object-store URI: fetch it to local disk first
    echo "PIPE front copied from BR_FRONT (gated below, like a trained S1)"
  elif [ "${BR_RANDOM_FRONT:-${BR_TINY_RANDOM_FRONT:-0}}" = 1 ]; then   # speed/memory bench only: no S1, quality meaningless
    [ "$SIZE" = tiny ] || [ "$STAGE" != full ] || { echo "PIPE_FAIL BR_RANDOM_FRONT=1 is for BR_STAGE=bench (speed/memory) only"; exit 1; }
    echo "random front: speed/memory bench only, never train on it" > $RO/RANDOM_FRONT
    $PY - <<PY || fail "random front" /dev/null
import sys, json, torch; sys.path.insert(0, "model"); import hybrid_byte as HB
torch.manual_seed(5); m = HB.HybridByte(12610, **json.loads('$FMBJ')); torch.save({"model": m.state_dict()}, "$FRONT"); print("TINY_FRONT_OK")
PY
  else
    spend_gate s1 0
    rm -rf $RO/s1   # train_hb_thumbdiag has no resume: an interrupted S1 restarts clean
    CL=""; [ "$CPU" = 1 ] && CL="--no-clip --device cpu"
    # 2026-11-24: BR_S1_NGPU=N trains S1 under torchrun on N GPUs (model/train_thumbdiag.py DDP: same global batch / LR / steps)
    $(TO ${BR_S1_TIMEOUT:-4h}) env BR_NGPU=${BR_S1_NGPU:-1} PY=$PY bash $HERE/trainpy.sh model/train_hb_thumbdiag.py --mb "$FMBJ" --data $TDD --out $RO/s1 --tag bigrun-s1-$SIZE --steps $S1STEPS --batch $S1B --grad-accum $S1GA \
      --lr 2.5e-4 --warmup $([ "$CPU" = 1 ] && echo 1 || echo 500) --eval-every $([ "$CPU" = 1 ] && echo $S1STEPS || echo 1000) \
      --eval-n $([ "$CPU" = 1 ] && echo 8 || echo 1000) --final-n $([ "$CPU" = 1 ] && echo 2 || echo 64) --seeds 1 $CL > $RO/s1.log 2>&1
    [ -f $RO/s1/ema-final.pt ] || fail "s1" $RO/s1.log
    cp $RO/s1/ema-final.pt $FRONT.tmp && mv $FRONT.tmp $FRONT   # atomic: a preemption mid-copy must not leave a torn front.pt
  fi
fi
# ---- 1b. caption gate on the front, whatever its source (review 2026-11-04 #6: a copied BR_FRONT used to skip it)
if [ ! -f $RO/front-gate.json ]; then
  $PY model/warm_hybrid_scratch.py $FRONT $RO/front-warm-hb.pt --mb "$FMBJ" --seed $SEED > $RO/front-gain.log 2>&1 || fail "front warm (shape mismatch? BR_FRONT must match BR_SIZE)" $RO/front-gain.log
  $PY model/gain_mb.py $RO/front-warm-hb.pt $TDD $([ "$CPU" = 1 ] && echo 8 || echo 1000) $RO/gain-front.json >> $RO/front-gain.log 2>&1 || fail "front gain" $RO/front-gain.log
  rm -f $RO/front-warm-hb.pt
  K3=$($PY model/p4x_rules.py k3s1 $RO/gain-front.json); RC3=$?
  echo "$K3" > $RO/front-gate.json
  echo "PIPE front gain vs shuffled $(python3 -c "import json;print(json.load(open('$RO/gain-front.json'))['gain_vs_shuffled']['bits'])") bits $K3"
  if [ $RC3 -ne 0 ]; then
    rm -f $RO/front-gate.json   # not cached: a re-run re-checks
    gate K3 1 "front caption->thumb gain < 8 bits vs shuffled captions: this front ignores captions. Do not train B on it."
    echo "$K3" > $RO/front-gate.json
  fi
fi
# ---- 2. warm B
WB=$RO/warm-B.pt
if [ "$ARCHN" = hybrid ]; then   # arm A: front + seeded random MegaByte image path (warm_hybrid_scratch, the p4x recipe)
  [ -f $WB ] || $PY model/warm_hybrid_scratch.py $FRONT $WB --mb "$MBJ" --front-mb "$FMBJ" --seed $SEED > $RO/warm-B.log 2>&1 || { rm -f $WB; fail "warm A" $RO/warm-B.log; }
elif [ "$ARCHN" = hybblk ]; then   # 2026-11-24 D: the same S1 HybridByte front + a seeded random 48-byte-patch image path (hn_warm.build_blk = pilot warm.py)
  [ -f $WB ] || $PY model/hn_warm.py $FRONT $WB --arch hybblk --mb "$MBJ" --hb-mb "$FMBJ" --seed $SEED $DEV > $RO/warm-B.log 2>&1 || { rm -f $WB; fail "warm D" $RO/warm-B.log; }
else
  [ -f $WB ] || $PY model/hn_warm.py $FRONT $WB --arch $ARCHN --hn "$HNJ" --hb-mb "$FMBJ" --seed $SEED > $RO/warm-B.log 2>&1 || { rm -f $WB; fail "warm B" $RO/warm-B.log; }
fi
echo "PIPE warm ok $(grep -h 'params\|OK' $RO/warm-B.log | tail -2 | tr '\n' ' ' | cut -c1-300)"
# ---- 2b. caption gate on warm B: caption vs empty caption val bits (thumb + image) on CGN COCO val_monitor images
if [ ! -f $RO/caption-gate.json ]; then
  $PY model/caption_gate.py $WB $COCO $CGN $RO/caption-gate.tmp.json --min-bits ${BR_CAPGATE_MIN_BITS:-4} > $RO/caption-gate.log 2>&1; RCG=$?
  [ -f $RO/caption-gate.tmp.json ] || fail "caption gate" $RO/caption-gate.log
  echo "PIPE caption gate $(python3 -c "import json;d=json.load(open('$RO/caption-gate.tmp.json'));print('PASS' if d['pass'] else 'FAIL', 'vs_empty', round(d['gain_bits_vs_empty'],2), 'lo95', round(d['gain_bits_vs_empty_lo95'],2), 'vs_shuffled', round(d['gain_bits_vs_shuffled'],2), 'n', d['n'])")"
  gate CAPGATE $RCG "warm B does not read the caption (caption vs empty-caption val bits not > 0, or < ${BR_CAPGATE_MIN_BITS:-4} bits vs shuffled). See $RO/caption-gate.tmp.json"
  mv $RO/caption-gate.tmp.json $RO/caption-gate.json
fi
# 2026-11-22 M run: BR_STAGE=gates stops here (a separate 1-GPU job trains + gates the new S1 front; the 8-GPU main run copies it as BR_FRONT)
}
if [ "${BR_OVERLAP_S1:-0}" = 1 ]; then
  # 2026-11-24 1B run: S1 (all GPUs) -> front gate -> warm -> caption gate run in the background while the CPUs pack COCO+CC3M+CC12M
  # (the GPUs would otherwise idle through the ~1 h prep). Either side failing stops the run; the other side is killed.
  echo "PIPE overlap: front chain (S1 on ${BR_S1_NGPU:-1} GPU) in the background, web prep in the foreground"
  ( front_chain ) & FPID=$!
  ( mix_stage ) & MPID=$!
  FRC=""; MRC=""
  while [ -z "$FRC" ] || [ -z "$MRC" ]; do   # fail fast: whichever side fails first kills the other (no GPU-hours burnt on a dead run)
    sleep $([ "$CPU" = 1 ] && echo 1 || echo 10)
    [ -z "$FRC" ] && ! kill -0 $FPID 2>/dev/null && { wait $FPID; FRC=$?; }
    [ -z "$MRC" ] && ! kill -0 $MPID 2>/dev/null && { wait $MPID; MRC=$?; }
    if [ "${FRC:-0}" != 0 ] || [ "${MRC:-0}" != 0 ]; then
      [ -z "$FRC" ] && killtree $FPID; [ -z "$MRC" ] && killtree $MPID; FPID=""
      [ -f $RO/STOP_SPEND ] && exit 6
      ls $RO/STOP_* > /dev/null 2>&1 && exit 3
      echo "PIPE_FAIL overlap: front chain rc=${FRC:-killed} web prep rc=${MRC:-killed} (see the PIPE lines above)"; exit 1
    fi
  done
  FPID=""; TRAIN=$MIX
  echo "PIPE overlap done $(date -u +%FT%TZ): front gates passed and the mix is packed"
else
  front_chain
fi
if [ "$STAGE" = gates ]; then rm -f $WB; echo "PIPE_GATES_DONE $(date -u +%FT%TZ) front + caption gates passed (warm-B.pt removed: the main run rebuilds it from front.pt, same seed)"; exit 0; fi
# ---- 3. smoke at the real batch (cudnn then auto; one OOM retry at grad-accum x2)
if [ ! -f $RO/smoke.ok ]; then
  for TRY in 1 2; do
    for S in $SDPA_TRY; do
      SDPA=$S; L=$RO/smoke-$S-ga$GA.log; rm -rf $RO/smoke
      eval $(TO 90m) $TRN model/train_hn.py $(base) $ARCH --data $TRAIN --init $WB --lr $LR --images $SMIM --evals 1 --eval-n $SMEN \
        --warmup 1 --ema 0.999 --dropout $DROP --save-every 0 --k4-warmup 1 --log-every 1 --tag bigrun-smoke --out $RO/smoke > $L 2>&1 \
      && grep -q "^BEST" $L \
      && $(TO 90m) $PY model/hn_p0_sample.py --ckpt $($PY -c "import json;print(json.load(open('$RO/smoke/best.json'))['ckpt'])") --label smoke \
           --evalset $RO/evalset-$SMEV-cfg6.json --out $RO/smoke --limit $SMN $ROWS >> $L 2>&1 \
      && { echo $S > $RO/sdpa.txt; echo $GA > $RO/ga.txt; echo "SMOKE_OK ga=$GA $(grep -h '^MEM' $L | tail -1)" > $RO/smoke.ok; break 2; }
    done
    # review note: GA x2 only when the trainer part OOMed (a sampler OOM after ^BEST is not fixed by GA x2)
    if grep -qi "out of memory" $RO/smoke-*-ga$GA.log 2>/dev/null && ! grep -q "^BEST" $RO/smoke-*-ga$GA.log && [ $TRY = 1 ]; then GA=$((GA * 2)); echo "PIPE_WARN OOM at real batch, retry grad-accum $GA"; else break; fi
  done
  [ -f $RO/smoke.ok ] || fail "smoke (cudnn + auto)" $(ls -t $RO/smoke-*.log | head -1)
  rm -rf $RO/smoke/*.pt
fi
SDPA=$(cat $RO/sdpa.txt); GA=$(cat $RO/ga.txt)
echo "PIPE smoke ok sdpa=$SDPA $(cat $RO/smoke.ok | cut -c1-300)"
# ---- 4. bench: BR_BENCH_RUNS (default 3; 1B sets 1 with more steps to avoid 3x startup/compile)
if [ -f ${STORE_OK:-/nonexistent} ]; then
  [ -f $RO/.cache-warm.done ] && echo "PIPE cache warm before bench: done" || echo "PIPE cache warm before bench: still running (cold-cache bias possible)"
fi
BENCH_RUNS=${BR_BENCH_RUNS:-3}; BENCH_FILES=""
for i in $(seq 1 $BENCH_RUNS); do
  [ -f $RO/bench-$i.json ] || spend_gate bench-$i 0
  if [ ! -f $RO/bench-$i.json ]; then
    rm -rf $RO/bench/$i
    eval $(TO 60m) $TRN model/train_hn.py $(base) $ARCH --data $TRAIN --init $WB --lr $LR --images 64000 --evals 1 --warmup 1000 --ema 0.999 --dropout $DROP \
      --bench $BN --bench-warmup $BW --tag bigrun-bench-$i --out $RO/bench/$i > $RO/bench-$i.log 2>&1 && cp $RO/bench/$i/bench.json $RO/bench-$i.json \
      || fail "bench $i" $RO/bench-$i.log
  fi
  BENCH_FILES="$BENCH_FILES $RO/bench-$i.json"
done
$PY bigrun/bigrun_cost.py $BENCH_FILES --rate ${BR_RATE:-2.0} --gpus $NGPU --images $IMAGES ${BR_COST_OVERHEAD:+--overhead $BR_COST_OVERHEAD} > $RO/cost.txt 2>&1 || fail cost $RO/cost.txt
echo "PIPE bench $(tr '\n' ' ' < $RO/cost.txt | cut -c1-600)"
# 2026-11-24: re-project the WHOLE rest of the run from the measured img/s (train + tail at BR_RATE x GPUs), check
# it against the in-VM projection cap, and write REPROJ.json (relayed to the box). Report only here; the PROJ gate below still decides.
$PY bigrun/reproj.py bench --cost $RO/cost.txt --images $IMAGES --gpus $NGPU --rate ${BR_RATE:-0} --spent "$($PY $HERE/spend.py usd $RO 2>/dev/null || echo 0)" \
  --tail-h ${BR_TAIL_H:-1.65} ${BR_PROJ_MAX_USD:+--proj-max $BR_PROJ_MAX_USD} ${BR_PLAN_IMG_S:+--plan-img-s $BR_PLAN_IMG_S} --out $RO/REPROJ.json 2>&1 | sed 's/^/PIPE reproj /'
if [ "$STAGE" != full ]; then echo "PIPE_BENCH_DONE $(date -u +%FT%TZ) (BR_STAGE=$STAGE: stopping before the long run; set BR_STAGE=full to train)"; exit 0; fi
if [ -f $RO/RANDOM_FRONT ] && [ "$SIZE" != tiny ]; then stop RANDOM "this run dir uses a random front (BR_RANDOM_FRONT=1): bench numbers only, no training"; fi
# ---- 5. the long run (resumable from ckpt-latest.pt). Spend cap inside the trainer (SPEND_CAP.json, exit 6); sync every SYNC_EVERY s
D=$RO/train
PJ=$(python3 -c "import re;t=open('$RO/cost.txt').read();m=re.search(r'PROJECTION images=\S+ usd=(\S+)',t);print(m.group(1) if m else 0)" 2>/dev/null || echo 0)
if [ -n "${MAX_USD:-}" ]; then
  python3 -c "import sys;pj,mx,sp=float(sys.argv[1]),float(sys.argv[2]),float(sys.argv[3]);sys.exit(0 if sp+pj<=mx else 1)" "$PJ" "$MAX_USD" "$($PY $HERE/spend.py usd $RO)" \
    || echo "PIPE_WARN projected train cost \$$PJ (cost.txt) + spent > MAX_USD \$$MAX_USD: the run WILL stop at the cap before BR_IMAGES (cosine not finished)"
fi
# 2026-11-22 M run: BR_PROJ_MAX_USD = what training may cost at most (box-side cap minus sampling/eval/mirror reserve). If the MEASURED bench
# projection + spent so far is over it, stop BEFORE training (a run that hits the cap mid-training has no final samples or scores).
PROJ_MODE=${BR_PROJ_MODE:-budget}
if [ "$PROJ_MODE" = floor ] && [ ! -f $D/best.json ] && [ ! -f $D/ckpt-latest.pt ]; then
  PROJ_FLOOR=${BR_PROJ_FLOOR:-0.65}
  PF_MSG=$(python3 -c '
import json, sys
from pathlib import Path
rp, fl = Path(sys.argv[1]), float(sys.argv[2])
if not rp.exists(): print("REPROJ.json missing"); sys.exit(1)
d = json.loads(rp.read_text())
vp, ips, pl, fit, pr = d.get("vs_plan"), d.get("img_per_s"), d.get("plan_img_per_s"), d.get("images_that_fit"), d.get("projected_total_usd")
if vp is None or float(vp) < fl: print(f"measured {ips} img/s ({vp}x plan {pl}) < floor {fl}x"); sys.exit(1)
print(f"measured {ips} img/s ({vp}x plan {pl} >= floor {fl}x), proj ${pr}, images_that_fit={fit}")
' "$RO/REPROJ.json" "$PROJ_FLOOR") || stop PROJ "floor mode: $PF_MSG"
  echo "PIPE proj floor ok: $PF_MSG"
elif [ -n "${BR_PROJ_MAX_USD:-}" ] && [ ! -f $D/best.json ] && [ ! -f $D/ckpt-latest.pt ]; then
  python3 -c "import sys;pj,mx,sp=float(sys.argv[1]),float(sys.argv[2]),float(sys.argv[3]);sys.exit(0 if pj>0 and sp+pj<=mx else 1)" "$PJ" "$BR_PROJ_MAX_USD" "$($PY $HERE/spend.py usd $RO)" \
    || stop PROJ "bench projection \$$PJ + spent \$$($PY $HERE/spend.py usd $RO) > BR_PROJ_MAX_USD \$$BR_PROJ_MAX_USD (or no projection): not starting the long run"
  echo "PIPE proj ok: train \$$PJ + spent <= \$$BR_PROJ_MAX_USD"
fi
if [ ! -f $D/best.json ]; then   # train_hn writes best.json only when the run ends (halt point or full length); a spend stop writes best-so-far.json
  spend_gate train 0
  rm -f $D/SPEND_CAP.json $D/best-so-far.json $D/HANG.json   # (review note: no stale hang marker after a re-launch)
  # 2026-11-14 preemption-safe saves: async, every BR_SAVE_EVERY steps OR BR_SAVE_EVERY_MIN minutes (GPU default 10), written to
  # BR_CKPT_LOCAL (fast local disk, optional) then copied to $D/ckpt-latest.pt; SIGTERM starts no new save (see model/ckpt_async.py)
  CKL=""; [ -n "${BR_CKPT_LOCAL:-}" ] && CKL="--ckpt-local ${BR_CKPT_LOCAL}/$(basename $RO)-train"
  SMIN=${BR_SAVE_EVERY_MIN:-$([ "$CPU" = 1 ] && echo 0 || echo 10)}
  RES=""; { [ -f $D/ckpt-latest.pt ] || ls ${BR_CKPT_LOCAL:-/nonexistent}/$(basename $RO)-train/ckpt-step*.pt > /dev/null 2>&1; } && RES="--resume $D/ckpt-latest.pt"
  # K3pre (p4x K3b, 2026-11-06): at the first eval >= BR_K3PRE_AT (default 12.5%) of BR_IMAGES the EMA's caption->thumb gain must be
  # >= 0.3 x this front's gain (gain-front.json). GPU: stop; CPU toy data: report. BR_K3PRE=off|report|stop overrides.
  export BR_K3PRE=${BR_K3PRE:-$([ "$CPU" = 1 ] && echo report || echo stop)} BR_K3PRE_S1=${BR_K3PRE_S1:-$RO/gain-front.json} BR_K3PRE_TDD=$TDD BR_K3PRE_MBJ="$FMBJ"
  export BR_K3PRE_N=${BR_K3PRE_N:-$([ "$CPU" = 1 ] && echo 8 || echo 1000)} BR_K3PRE_AT=${BR_K3PRE_AT:-0.125}
  echo "PIPE k3pre $BR_K3PRE at ${BR_K3PRE_AT} x $IMAGES images, n=$BR_K3PRE_N"
  ( while sleep $SYNC_EVERY; do bash $HERE/ckpt_sync.sh $RO >> $RO/sync.log 2>&1; done ) & SYNCER=$!
  # 2026-11-24: live re-projection from the trainer's own STEP img/s after ~10 min of real training, then every 30 min.
  ( sleep ${BR_REPROJ_FIRST_S:-600}; while :; do
      $PY bigrun/reproj.py live --train-log $RO/train.log --window ${BR_REPROJ_WINDOW:-30} --images $IMAGES --gpus $NGPU --rate ${BR_RATE:-0} \
        --spent "$($PY $HERE/spend.py usd $RO 2>/dev/null || echo 0)" --tail-h ${BR_TAIL_H:-1.65} ${BR_PROJ_MAX_USD:+--proj-max $BR_PROJ_MAX_USD} \
        ${BR_PLAN_IMG_S:+--plan-img-s $BR_PLAN_IMG_S} --out $RO/REPROJ-live.json 2>&1 | sed 's/^/PIPE reproj-live /'
      sleep ${BR_REPROJ_EVERY_S:-1800}; done ) & REPROJW=$!
  [ -n "$BPDG" ] && export BR_BPD_GUARD=$BPDG && echo "PIPE bpd guard $BPDG (first eval at/after step STEP must score <= MAX)"
  # review note: hang watchdog. BR_HANG_MIN > 0: no new train.log line for that long -> HANG.json, TERM then KILL the trainer;
  # the pipeline then fails (the guard does not restart a FAIL; the driver mirrors and stops the VM), so a hung run bills <= BR_HANG_MIN
  HANGW=""
  if [ "${BR_HANG_MIN:-0}" -gt 0 ]; then
    ( while sleep 60; do a=$(( $(date +%s) - $(stat -c %Y $RO/train.log 2>/dev/null || date +%s) )); if [ $a -gt $(( BR_HANG_MIN * 60 )) ]; then
        echo "{\"hang_s\": $a, \"time\": \"$(date -u +%FT%TZ)\"}" > $D/HANG.json; echo "PIPE_HANG train.log silent ${a}s: stopping the trainer" >> $RO/train.log
        pkill -TERM -f "model/train_hn.py.*--out $D" ; sleep 90; pkill -KILL -f "model/train_hn.py.*--out $D"; exit 0; fi; done ) & HANGW=$!
  fi
  eval $TRN model/train_hn.py $(base) $ARCH --data $TRAIN --init $WB --lr $LR --images $IMAGES --evals $EVS --eval-n $EN \
    --warmup $WU --ema 0.999 --dropout $DROP --save-every $SVE --save-every-min $SMIN $CKL ${BR_EXTRA_EVAL_STEPS:+--extra-eval-steps $BR_EXTRA_EVAL_STEPS} --halt-images $HALT --k4-warmup $K4W --log-every $LOGE --tag bigrun-$SIZE --out $D $RES >> $RO/train.log 2>&1
  kill $SYNCER $HANGW ${REPROJW:-} 2>/dev/null; SYNCER=""
  [ -f $D/HANG.json ] && [ ! -f $D/best.json ] && pkill -KILL -f "model/train_hn.py.*--out $D"; [ -f $D/HANG.json ] && [ ! -f $D/best.json ] && fail "train HUNG ($(tr -d '\n' < $D/HANG.json)); ckpt-latest.pt is the last periodic save" $RO/train.log
  if [ -f $D/SPEND_CAP.json ]; then
    sync_now
    stop SPEND "train stopped at the cap: $(tr -d '\n' < $D/SPEND_CAP.json | cut -c1-300). ckpt-latest.pt saved and synced; raise MAX_USD (after review) and re-launch to resume."
  fi
  if [ -f $D/K3PRE.json ] && [ ! -f $D/best.json ] && grep -q '"ok": false' $D/K3PRE.json && grep -q '"mode": "stop"' $D/K3PRE.json; then
    sync_now
    stop K3PRE "mid-run caption check failed: $(python3 -c "import json;d=json.load(open('$D/K3PRE.json'));print('gain',round(d['pre_gain_bits'],2),'bits < need',d['need'],'(0.3 x S1',round(d['s1_gain_bits'],2),') at',d['images_seen'],'images')"). The model stopped reading captions; do not continue this run."
  fi
  if [ -f $D/BPDGUARD.json ] && [ ! -f $D/best.json ] && grep -q '"ok": false' $D/BPDGUARD.json && grep -q '"mode": "stop"' $D/BPDGUARD.json; then
    sync_now
    stop BPDGUARD "early COCO val bpd guard failed: $(tr -d '\n' < $D/BPDGUARD.json | cut -c1-300). Pre-registered stop (the plan, section 10); do not continue this run."
  fi
  [ -f $D/best.json ] || fail "train (re-run this script to resume from ckpt-latest.pt)" $RO/train.log
  sync_now
fi
echo "PIPE train done $(date -u +%FT%TZ) $(grep -h '^CUBEVAL\|^EVAL_EXTRA' $RO/train.log | tail -2 | tr '\n' ' ' | cut -c1-300) best: $(python3 -c "import json;d=json.load(open('$D/best.json'));print('step',d['step'],'bpd',round(d['bits_per_dim'],4),'pick',d.get('pick_rule'),(d.get('pick') or {}).get('r1_mean'),'cc3m_bpd',(d.get('cc3m_val') or {}).get('bits_per_dim'))")"
# ---- 6. final samples
CK=$($PY -c "import json;print(json.load(open('$D/best.json'))['ckpt'])")
# 2026-11-06: one spend gate per (cfg, seed) file, with that file's estimated cost from the last measured sampling speed (was one gate
# before all 4 files: at BR_EVAL_N=1000 the 4 files are ~45 min on b87 and ~2.5 h on b300, all past a cap hit after the first)
SPIDS=(); SLOGS=()
for CF in 3 6; do for SS in ${BR_SAMPLE_SEEDS:-1234 5678}; do
  OUTF=$RO/samples/samples-final-cfg$CF-s$SS.npz; [ -f $OUTF ] && continue
  IPS=$(grep -h '^P0_SAMPLE_DONE' $RO/sample-cfg*-s*.log $RO/smoke-*.log 2>/dev/null | tail -1 | python3 -c "import sys,json;l=sys.stdin.read().strip();print(json.loads(l.split(' ',1)[1])['img_per_s'] if l else 0)" 2>/dev/null || echo 0)
  # 2026-11-16 fix: AR sampling cost is ~flat in batch size up to the row budget (BR_EVAL_ROWS, 256 rows = 128 images with cfg), so a
  # 4-image smoke speed must not be scaled linearly to 128 images (old estimate: ~$5.47 per file vs ~$0.15 real). Estimate = measured
  # seconds per call x the number of row batches, with the measured call counted as at least one full batch.
  EST=$(grep -h '^P0_SAMPLE_DONE' $RO/sample-cfg*-s*.log $RO/smoke-*.log 2>/dev/null | tail -1 | python3 -c "
import sys,json,math
l=sys.stdin.read().strip(); n,r=float(sys.argv[1]),float(sys.argv[2] or 0); rows=float(sys.argv[3])
if not l: print(0); sys.exit()
d=json.loads(l.split(' ',1)[1]); per=max(1.0,rows/2); sec=float(d.get('seconds',0)); nm=float(d.get('n',1))
print(round(sec*math.ceil(n/per)/max(1,math.ceil(nm/per))/3600*r,2))" "$EVN" "${BR_RATE:-0}" "${BR_EVAL_ROWS:-256}" 2>/dev/null || echo 0)
  if [ "$NGPU" -gt 1 ]; then
    # 2026-11-21 bigpatch: on a multi-GPU VM every (cfg, seed) file runs at the same time on its own GPU (round robin). Each file is the
    # SAME single call as on 1 GPU (same captions, seed, rows, batch order), so the samples follow the locked protocol exactly; only the
    # wall clock changes. The gate charges one file's time x all billed GPUs (the others sit idle meanwhile).
    G=$(( ${#SPIDS[@]} % NGPU ))
    spend_gate "samples cfg$CF s$SS on GPU $G of $NGPU (~$EVN imgs at ${IPS:-?} img/s, parallel)" "$( [ ${#SPIDS[@]} = 0 ] && python3 -c "print(round(float('${EST:-0}')*$NGPU,2))" || echo 0)"
    CUDA_VISIBLE_DEVICES=$G $(TO ${BR_SAMPLE_TIMEOUT:-3h}) $PY model/hn_p0_sample.py --ckpt $CK --label final-cfg$CF-s$SS --evalset $RO/evalset-final-cfg$CF.json --out $RO/samples --seed $SS \
      --limit $EVN $ROWS > $RO/sample-cfg$CF-s$SS.log 2>&1 &
    SPIDS+=($!); SLOGS+=("cfg$CF-s$SS")
    continue
  fi
  spend_gate "samples cfg$CF s$SS (~$EVN imgs at ${IPS:-?} img/s)" "$EST"
  $PY model/hn_p0_sample.py --ckpt $CK --label final-cfg$CF-s$SS --evalset $RO/evalset-final-cfg$CF.json --out $RO/samples --seed $SS --limit $EVN $ROWS \
    > $RO/sample-cfg$CF-s$SS.log 2>&1 || fail "sample cfg$CF seed $SS" $RO/sample-cfg$CF-s$SS.log
done; done
SFAIL=""; for i in "${!SPIDS[@]}"; do wait ${SPIDS[$i]} || SFAIL="$SFAIL ${SLOGS[$i]}"; done
[ -z "$SFAIL" ] || fail "parallel samples failed:$SFAIL" $RO/sample-${SFAIL##* }.log
echo "PIPE samples done"
# ---- 7. scores
spend_gate scores 0
$PY evaluation/cfg_compare.py --dir $RO/samples --prefix final --cfgs 3 6 --seeds ${BR_SAMPLE_SEEDS:-1234 5678} --out $RO/eval/cfg-compare.json \
  > $RO/eval/cfg-compare.txt 2>&1 || fail "cfg compare" $RO/eval/cfg-compare.txt
$PY evaluation/fid64.py --dir $RO/samples --prefix final --cfgs 3 6 --seeds ${BR_SAMPLE_SEEDS:-1234 5678} --data $COCO --n-real $NREAL --out $RO/eval/fid.json \
  > $RO/eval/fid.txt 2>&1 || fail "fid" $RO/eval/fid.txt
echo "PIPE eval $(tr '\n' ' ' < $RO/eval/cfg-compare.txt | cut -c1-400) | $(tr '\n' ' ' < $RO/eval/fid.txt | cut -c1-200)"
sync_now
echo "PIPE spent \$$($PY $HERE/spend.py usd $RO) (wall clock x BR_RATE=${BR_RATE:-unset}, plus BR_SPENT_USD)"
echo "PIPE_ALL_DONE $(date -u +%FT%TZ)"
