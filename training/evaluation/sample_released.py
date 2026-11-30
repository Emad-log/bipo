#!/usr/bin/env python3
"""Sample the locked eval set with the released weights, in the format score_point.py reads.

    python training/evaluation/sample_released.py --weights weights/byte-model-1b-ema-step1093750.safetensors \
        --evalset eval/coco_test_1024.json --out runs/eval/samples

Writes samples-final-cfg{3,6}-s1234.npz (images uint8 (N,64,64,3), thumbs (N,8,8,3), captions, idx). Batches are seeded per
batch, so pixels will not match the original run's samples bit for bit; scores should agree within the reported noise.
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from bytemodel import generate, load  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", required=True)
    ap.add_argument("--evalset", default="eval/coco_test_1024.json")
    ap.add_argument("--out", required=True)
    ap.add_argument("--cfgs", nargs="+", type=float, default=[3.0, 6.0])
    ap.add_argument("--seed", type=int, default=1234)
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--dtype", choices=["fp32", "bf16"], default="bf16")
    ap.add_argument("--limit", type=int, default=0, help="only the first N captions (quick check; scoring needs all 1,024)")
    a = ap.parse_args()
    items = json.load(open(a.evalset))["items"]
    if a.limit:
        items = items[:a.limit]
    caps = [it["caption"] for it in items]
    model = load(a.weights, a.device, torch.bfloat16 if a.dtype == "bf16" else torch.float32)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    for cfg in a.cfgs:
        imgs, ths = [], []
        for b in range(0, len(caps), a.batch):
            im, th = generate(model, caps[b:b + a.batch], cfg=cfg, seed=a.seed + b)
            imgs.append(im)
            ths.append(th)
            print(f"cfg {cfg:g}: {b + len(im)}/{len(caps)}", flush=True)
        np.savez(out / f"samples-final-cfg{cfg:g}-s{a.seed}.npz", images=np.concatenate(imgs), thumbs=np.concatenate(ths),
                 captions=np.array(caps), idx=np.array([it["idx"] for it in items]))
    print("wrote", out)


if __name__ == "__main__":
    main()
