"""Command-line sampler: captions in, PNGs out.

Example (weights in ./weights, see scripts/download_weights.sh)::

    bytemodel-sample "A red double decker bus driving down a city street." "A man surfing on a large wave in the ocean."

Writes ``00.png, 01.png, ...`` (one per caption, upscaled 4x with nearest-neighbour) and ``grid.png`` to ``--out``.
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from .model import CAP_MAX, encode_captions, generate, load

DTYPES = {"fp32": torch.float32, "bf16": torch.bfloat16}
DEFAULT_WEIGHTS = "weights/byte-model-1b-ema-step1093750.safetensors"


def default_device() -> str:
    if torch.cuda.is_available():
        return "cuda"
    if getattr(torch.backends, "mps", None) is not None and torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def native_bf16(device: str) -> bool:
    """True only where bf16 is fast in hardware (NVIDIA compute capability 8.0+, e.g. A100 / RTX 30xx and newer).
    Older GPUs such as the T4 report bf16 as "supported" through slow emulation, so they get fp32."""
    if not device.startswith("cuda") or not torch.cuda.is_available():
        return False
    return torch.cuda.get_device_capability(torch.device(device))[0] >= 8


def parse_args(argv=None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(prog="bytemodel-sample", description="Draw 64x64 images from captions with byte-model.")
    ap.add_argument("captions", nargs="+", help=f"one or more captions (each at most {CAP_MAX} UTF-8 bytes, no newlines)")
    ap.add_argument("--weights", default=DEFAULT_WEIGHTS,
                    help=f"path to the .safetensors file; config.json must sit next to it (default: {DEFAULT_WEIGHTS})")
    ap.add_argument("--cfg", type=float, default=3.0,
                    help="classifier-free guidance weight: 3 = more natural (default), 6 = follows the caption harder, 1 = off")
    ap.add_argument("--seed", type=int, default=1234, help="random seed (same seed + same captions + same device = same images)")
    ap.add_argument("--out", default="samples", help="output directory (default: samples)")
    ap.add_argument("--device", default=default_device(), help="cuda, cuda:N, mps or cpu (default: best available)")
    ap.add_argument("--dtype", choices=sorted(DTYPES), default=None,
                    help="default: bf16 on GPUs with native bf16 (compute capability 8.0+), else fp32. "
                         "bf16 is faster and halves memory; outputs differ slightly from fp32")
    ap.add_argument("--scale", type=int, default=4, help="upscale factor for the saved PNGs (nearest-neighbour, default 4)")
    return ap.parse_args(argv)


def main(argv=None) -> int:
    a = parse_args(argv)
    try:
        encode_captions(a.captions)   # check captions before loading 1.9 GB of weights
    except ValueError as e:
        print(f"error: {e}", file=sys.stderr)
        return 2
    if not Path(a.weights).is_file():
        print(f"error: weights not found at {a.weights} (run: bash scripts/download_weights.sh, or pass --weights)",
              file=sys.stderr)
        return 2
    if a.dtype is None:
        a.dtype = "bf16" if native_bf16(a.device) else "fp32"
    t0 = time.time()
    model = load(a.weights, a.device, DTYPES[a.dtype])
    print(f"loaded {sum(p.numel() for p in model.parameters()):,} params on {a.device} ({a.dtype}) in {time.time() - t0:.0f}s")

    def progress(done: int, total: int) -> None:
        if done % 32 == 0 or done == total:
            print(f"  block {done}/{total}", flush=True)

    t0 = time.time()
    images, _ = generate(model, a.captions, cfg=a.cfg, seed=a.seed, progress=progress)
    print(f"{len(images)} image(s) in {time.time() - t0:.0f}s")

    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    side = 64 * a.scale
    for i, im in enumerate(images):
        Image.fromarray(im).resize((side, side), Image.NEAREST).save(out / f"{i:02d}.png")
    grid = np.concatenate(list(images), 1)
    Image.fromarray(grid).resize((side * len(images), side), Image.NEAREST).save(out / "grid.png")
    print(f"wrote {len(images)} PNG(s) + grid.png to {out}/")
    return 0


if __name__ == "__main__":
    sys.exit(main())
