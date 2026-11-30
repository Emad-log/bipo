#!/usr/bin/env bash
# Download the byte-model 1B weights (CC BY-NC 4.0, see WEIGHTS_LICENSE) into ./weights and verify their checksums.
#   bash scripts/download_weights.sh            # or: WEIGHTS_BASE=<mirror URL> bash scripts/download_weights.sh
set -euo pipefail
# TODO before publishing: replace <hf-user> with the Hugging Face account that hosts the weights.
BASE="${WEIGHTS_BASE:-https://huggingface.co/<hf-user>/byte-model-1b/resolve/main}"
DIR="${WEIGHTS_DIR:-weights}"
mkdir -p "$DIR"
for f in byte-model-1b-ema-step1093750.safetensors config.json; do
  if [ ! -s "$DIR/$f" ]; then
    curl -fL --retry 3 -o "$DIR/$f.part" "$BASE/$f"
    mv "$DIR/$f.part" "$DIR/$f"
  fi
done
cd "$DIR"
cat > SHA256SUMS <<'SUMS'
659381e41c9043d425f6fcbb8e0d70d48c0c59e3e08f19c68c2c82dd11ea87b4  byte-model-1b-ema-step1093750.safetensors
390b5a5ea50d749fc85661a69084d1809c2f3c83627947345f98485c6f27cdab  config.json
SUMS
if command -v sha256sum >/dev/null; then sha256sum -c SHA256SUMS; else shasum -a 256 -c SHA256SUMS; fi
echo "weights ready in $DIR/"
