#!/usr/bin/env python3
"""p0_sample.py (unchanged, run in-process) with hnet checkpoints supported: mb_final.load builds HNetChunkHybrid from settings_t2i and
t2i_sampling.sample_ext routes hnet models to hn_sample.sample_hn (hb / flat checkpoints behave exactly as with p0_sample.py).
2026-11-24 D: arch "hybblk" checkpoints need nothing extra here: mb_final.load builds hybrid_block.HybridBlock from settings_t2i
(arch + mb) and train_mb_cub.sample_any (installed by the mb_final import below) routes model.arch == "hybblk" to sample_blk.
  BYTE_RES=64 python model/hn_p0_sample.py --ckpt X --label L --evalset E --out DIR [--seed S] [--limit N] [--rows R]"""
import os, runpy, sys
from pathlib import Path
HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent / "evaluation"), str(HERE.parent / "data")]
os.environ.setdefault("BYTE_RES", "64")
import hn_arch as HA  # noqa: E402
HA.install_load()                      # imports mb_final -> train_mb_cub (patches sample_ext to sample_any)
import t2i_sampling as TS  # noqa: E402
HA.install_sampling(TS)
runpy.run_path(str(HERE / "p0_sample.py"), run_name="__main__")
