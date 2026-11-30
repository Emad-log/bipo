#!/usr/bin/env python3
"""Hybrid stage 1 (2026-10-13): train the FLAT FRONT of a fresh HybridByte (one global position per byte) on caption -> 8x8 thumbnail
only (first 321 bytes), exact train_thumbdiag.py recipe/data/eval. Only front params + global blocks get gradients (the image patch
embedding / local decoder are unused here and are filled from mbcc later by warm_hybrid.py).
Usage: python model/train_hb_thumbdiag.py --mb JSON [train_thumbdiag args]"""
from __future__ import annotations
import sys, json
from pathlib import Path
HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent / "evaluation"), str(HERE.parent / "data")]
i = sys.argv.index("--mb"); MB = json.loads(sys.argv[i + 1]); del sys.argv[i:i + 2]
import hybrid_byte as HB  # noqa: E402
import train_thumbdiag as TD  # noqa: E402
TD.GPTByte = lambda cfg: HB.HybridByte(12610, **MB)
if __name__ == "__main__":
    print("HB_FRONT " + json.dumps(MB), flush=True)
    TD.main()
