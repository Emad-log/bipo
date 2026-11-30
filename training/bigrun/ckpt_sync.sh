#!/bin/bash
# Off-box checkpoint sync for one big-run output dir (2026-11-05). Copies what a resume or a write-up needs to $CKPT_URI/<run name>/.
#   bash bigrun/ckpt_sync.sh RUN_DIR
# CKPT_URI is a PLACEHOLDER you set on the GPU box (never commit a real value):
#   s3://...      -> aws s3 cp per changed file (credentials from that box's own env / profile, never from this repo)
#   gs://...      -> gsutil cp per changed file
#   anything else -> rsync (a local/mounted path, or an ssh target your box already trusts)
#   BR_SYNC_CMD   -> optional custom command, run as: $BR_SYNC_CMD SRC_FILE DEST_URI   (overrides the above)
# 2026-11-06: only CHANGED files are sent. The files are hard-linked into $RO/.sync-stage (a consistent snapshot: a checkpoint replaced
# mid-sync keeps its old inode there); a file is sent only if its sha256 differs from the one last sent to this DEST
# ($RO/.sync-sent-<dest hash>.json, updated per file after a successful send). sha256 values are cached by (inode, size, mtime) in
# $RO/.sync-hashcache.json, so the ~20 unchanged EMA snapshots are neither re-read nor re-uploaded. Nothing is deleted at the destination.
# Unset CKPT_URI -> prints a PIPE_WARN and exits 0 (the run continues with NO off-box copy).
# Every sync uploads SYNC-MANIFEST.sha256 (sha256 of every file sent) last; for rsync/local targets it is re-checked at the destination.
set -u
RO=${1:?usage: ckpt_sync.sh RUN_DIR}
if [ -z "${CKPT_URI:-}" ]; then echo "PIPE_WARN CKPT_URI unset: no off-box checkpoint sync for $(basename $RO) (set CKPT_URI to enable)"; exit 0; fi
NAME=$(basename "$RO"); DEST="${CKPT_URI%/}/$NAME"; T0=$(date +%s)
cd "$RO" || exit 1
# what to send: resume state + evidence. ema-step*.pt are the eval snapshots (best.json points at one of them).
FILES=$(ls -1 front.pt warm-B.pt gain-*.json front-gate*.json caption-gate*.json spend.json cost.txt bench-*.json smoke.ok sdpa.txt ga.txt \
  web-layout.json web-manifest.json STORE-OK.json torch-version.txt REPROJ.json REPROJ-live.json train/K3PRE.json train/BPDGUARD.json \
  STOP_* evalset-*.json train/ckpt-latest.pt train/ema-step*.pt train/evals.jsonl train/evals-extra.jsonl train/best.json train/best-so-far.json \
  train/SPEND_CAP.json train/K4.json train/KC.json train/halt.json train/status.json train/init.json train/PREEMPTED.json *.log eval/* samples/* \
  BENCH1-VERDICT.* s*/hn_json.txt s*/warm-*.pt s*/smoke.ok s*/sdpa.txt s*/bench-*.json s*/*.log s*/b/ckpt-latest.pt s*/b/ema-step*.pt \
  s*/b/evals.jsonl s*/b/evals-extra.jsonl s*/b/best.json s*/b/best-so-far.json s*/b/SPEND_CAP.json s*/b/K4.json s*/b/halt.json \
  s*/b/status.json s*/b/init.json s*/b/PREEMPTED.json s*/perimg/* 2>/dev/null | grep -v '\.tmp$')
# 2026-11-10: the s*/... entries are bench 1's layout (bench1_cub.sh -> run_hn.sh: B1_OUT/s<seed>/b/ckpt-latest.pt), so a bench-1 VM that
# has to be recreated resumes from CKPT_URI instead of starting over.
# 2026-11-24 1B run: BR_SYNC_SKIP_WARM=1 -> warm-B.pt (3.8 GB, rebuilt from front.pt with the same seed) is not relayed
[ "${BR_SYNC_SKIP_WARM:-0}" = 1 ] && FILES=$(printf '%s\n' $FILES | grep -v '^warm-B\.pt$')
[ -n "$FILES" ] || { echo "PIPE_SYNC nothing to sync yet"; exit 0; }
STAGE=.sync-stage; rm -rf "$STAGE"; mkdir -p "$STAGE"
for f in $FILES; do mkdir -p "$STAGE/$(dirname "$f")"; ln "$f" "$STAGE/$f" 2>/dev/null || cp -p "$f" "$STAGE/$f" || { echo "PIPE_SYNC_ERR stage $f"; exit 1; }; done
# manifest of exactly what is staged + the list of files whose CONTENT differs from what was last sent to this DEST (sha256, cached by
# inode/size/mtime so unchanged files are not re-hashed). Content-based on purpose: size/mtime tools (aws s3 sync, rsync quick check)
# can skip a same-size checkpoint rewritten before the previous upload finished.
SENT=".sync-sent-$(printf %s "$DEST" | sha256sum | cut -c1-12).json"
python3 - "$STAGE" "$SENT" $FILES > .sync-todo.tmp <<'PYEOF' || { echo "PIPE_SYNC_ERR manifest"; exit 1; }
import hashlib, json, os, sys
st, sent_p, files = sys.argv[1], sys.argv[2], sys.argv[3:]; cp = ".sync-hashcache.json"
def load(p):
    try: return json.load(open(p))
    except Exception: return {}
cache, sent = load(cp), load(sent_p); new = {}; man = []
for f in files:
    s = os.stat(os.path.join(st, f)); key = f"{s.st_ino}:{s.st_size}:{s.st_mtime_ns}"
    h = cache.get(f, {}).get(key)
    if h is None:
        d = hashlib.sha256()
        with open(os.path.join(st, f), "rb") as fh:
            for b in iter(lambda: fh.read(1 << 22), b""): d.update(b)
        h = d.hexdigest()
    new[f] = {key: h}; man.append(f"{h}  {f}")
    if sent.get(f) != h: print(f"{h} {f}")
json.dump(new, open(cp + ".tmp", "w")); os.replace(cp + ".tmp", cp)
open("SYNC-MANIFEST.sha256.tmp", "w").write("\n".join(man) + "\n")
PYEOF
mv SYNC-MANIFEST.sha256.tmp SYNC-MANIFEST.sha256
NB=$(du -cb $FILES | tail -1 | cut -f1); RC=0; NS=0; SB=0
send() {   # $1 = relative file (read from the stage snapshot)
  if [ -n "${BR_SYNC_CMD:-}" ]; then (cd "$STAGE" && $BR_SYNC_CMD "$1" "$DEST/$1")
  else case "$DEST" in
    s3://*) aws s3 cp --only-show-errors "$STAGE/$1" "$DEST/$1" ;;
    gs://*) gsutil -q cp "$STAGE/$1" "$DEST/$1" ;;
    *)      rsync -a -I --mkpath "$STAGE/$1" "$DEST/$1" 2>/dev/null || { mkdir -p "$(dirname "$DEST/$1")" 2>/dev/null; rsync -a -I "$STAGE/$1" "$DEST/$1"; } ;;
  esac; fi
}
while read -r H F; do
  [ -n "$F" ] || continue
  if send "$F"; then
    NS=$((NS + 1)); SB=$((SB + $(stat -c %s "$STAGE/$F")))
    python3 -c "import json,sys,os;p,f,h=sys.argv[1:4];d=json.load(open(p)) if os.path.exists(p) else {};d[f]=h;json.dump(d,open(p+'.tmp','w'));os.replace(p+'.tmp',p)" "$SENT" "$F" "$H"
  else RC=1; echo "PIPE_SYNC_ERR $F"; fi
done < .sync-todo.tmp
rm -f .sync-todo.tmp
cp SYNC-MANIFEST.sha256 "$STAGE/SYNC-MANIFEST.sha256"; send SYNC-MANIFEST.sha256 || RC=1
rm -rf "$STAGE"
VER="unverified (object store: check the manifest from a second machine)"
case "$DEST" in s3://*|gs://*) ;; *) if [ -z "${BR_SYNC_CMD:-}" ] && [ -d "$DEST" ]; then
  (cd "$DEST" && sha256sum --quiet -c SYNC-MANIFEST.sha256) && VER="sha256 verified at destination" || { VER="SHA256 MISMATCH"; RC=1; }; fi ;; esac
N=$(echo "$FILES" | wc -l)
if [ $RC = 0 ]; then echo "PIPE_SYNC ok $N files $((NB / 1000000)) MB ($NS changed, $((SB / 1000000)) MB sent) in $(( $(date +%s) - T0 ))s -> \$CKPT_URI/$NAME ($VER)"
else echo "PIPE_SYNC_FAIL $N files -> \$CKPT_URI/$NAME ($VER); the run continues, fix the target"; fi
exit $RC
