#!/usr/bin/env bash
# Download the BIPO-1B weights (CC BY-NC 4.0, see WEIGHTS_LICENSE) into ./weights and verify their checksums.
#   bash scripts/download_weights.sh            # or: WEIGHTS_BASE=<mirror URL> bash scripts/download_weights.sh
set -euo pipefail
BASE="${WEIGHTS_BASE:-https://huggingface.co/emadgg/bipo-1b/resolve/main}"
DIR="${WEIGHTS_DIR:-weights}"
mkdir -p "$DIR"
for f in bipo-1b-ema-step1093750.safetensors config.json; do
  if [ ! -s "$DIR/$f" ]; then
    curl -fL --retry 3 -o "$DIR/$f.part" "$BASE/$f"
    mv "$DIR/$f.part" "$DIR/$f"
  fi
done
cd "$DIR"
cat > SHA256SUMS <<'SUMS'
659381e41c9043d425f6fcbb8e0d70d48c0c59e3e08f19c68c2c82dd11ea87b4  bipo-1b-ema-step1093750.safetensors
4d5b59eb93b68cd9fb5f23467c6fb21c4a34c763f38b5a3f47c61723e29f4e73  config.json
SUMS
if command -v sha256sum >/dev/null; then sha256sum -c SHA256SUMS; else shasum -a 256 -c SHA256SUMS; fi
echo "weights ready in $DIR/"
