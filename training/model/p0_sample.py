#!/usr/bin/env python3
"""Phase 0: sample the fixed eval set (ab64 + recall512 = 576 captions), cfg 3, seed 1234, one call (fixed order).
  BYTE_RES=64|128 python model/p0_sample.py --ckpt X --label L --evalset E --out DIR [--cached]"""
import argparse, json, os, sys, time
from pathlib import Path
import numpy as np, torch
sys.path.insert(0, str(Path(__file__).resolve().parent))
import p0_common as P
ap = argparse.ArgumentParser(); ap.add_argument("--ckpt", required=True); ap.add_argument("--label", required=True)
ap.add_argument("--evalset", required=True); ap.add_argument("--out", required=True); ap.add_argument("--cached", action="store_true")
ap.add_argument("--rows", type=int, default=256); ap.add_argument("--seed", type=int, default=0); ap.add_argument("--limit", type=int, default=0)
a = ap.parse_args(); out = Path(a.out); out.mkdir(parents=True, exist_ok=True); dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")   # cpu only for the CPU pipeline dry run
from t2i_sampling import generate_ext
E = json.loads(Path(a.evalset).read_text())
caps = [r["caption"] for r in E["ab64"]] + [r["caption"] for r in E["recall512"]]
if a.limit: caps = caps[:a.limit]
m, step = P.load_model(a.ckpt, dev, cached=a.cached)
_sync = torch.cuda.synchronize if dev.type == "cuda" else (lambda: None)
_sync(); t0 = time.time()
im, th = generate_ext(m, caps, E["cfg"], dev, a.seed or E["seed"], 8, rows=a.rows)  # Phase 1c: --seed for a 2nd sampling seed
_sync(); dt = time.time() - t0
np.savez_compressed(out / f"samples-{a.label}.npz", images=im, thumbs=th, captions=np.array(caps))
r = {"label": a.label, "ckpt": a.ckpt, "step": step, "n": len(caps), "seconds": round(dt, 1), "img_per_s": round(len(caps) / dt, 3),
     "cached": a.cached, "rows": a.rows, "res": int(os.environ.get("BYTE_RES", "64")), "gpu": torch.cuda.get_device_name(0) if dev.type == "cuda" else "cpu"}
(out / f"sample-{a.label}.json").write_text(json.dumps(r, indent=1)); print("P0_SAMPLE_DONE", json.dumps(r), flush=True)
