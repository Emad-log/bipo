#!/usr/bin/env python3
"""Caption info-gain probe for any MegaByte ckpt (2026-10-13): teacher-forced bits per 8x8 thumbnail on the COCO thumbdiag val_monitor
set (same captions / derangement as warmstart_coco4.gain): own vs shuffled, own vs null. >0 = the caption is actually read.
Usage: python model/gain_mb.py CKPT THUMBDIR N OUT.json"""
import sys, json, numpy as np, torch
from pathlib import Path
HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent / "evaluation"), str(HERE.parent / "data")]
import megabyte as M, train_thumbdiag as TD, coco_eval as CE  # noqa: E402,E401
ckp, tdir, n, outp = sys.argv[1], sys.argv[2], int(sys.argv[3]), sys.argv[4]
dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
ck = torch.load(ckp, map_location="cpu", weights_only=False)
mb = ck.get("settings_t2i", {}).get("mb") or dict(d_global=960, n_global=7, h_global=15, d_local=384, n_local=4, h_local=6, patch=12)
import hybrid_byte as HB  # noqa: E402
_arch = ck.get("settings_t2i", {}).get("arch")
if _arch == "hybrid128":
    import hybrid128 as H128  # noqa: E402
    m = H128.Hybrid128(**mb)
elif _arch == "hybblk":   # 2026-11-24 D: thumb_bits feeds 320 bytes = HybridBlock's flat front only (the pipeline's front gate still probes the S1 HybridByte)
    import hybrid_block as HK  # noqa: E402
    m = HK.HybridBlock(12610, **mb)
else:
    m = (HB.HybridByte if _arch == "hybrid" else M.MegaByte)(12610, **mb)
m.load_state_dict({k: v.float() for k, v in ck["model"].items()}, strict=True); m.to(dev).eval()
z = np.load(Path(tdir) / "thumbs.npz"); cva = json.loads((Path(tdir) / "caps.json").read_text())["val"]
n_req = n; n = min(n, len(cva), len(z["val"]))   # 2026-11-14: small val sets (fake / smoke data) used to IndexError at n=1000
if n < 2:
    raise SystemExit(f"GAIN_MB_FAIL only {n} val thumbs in {tdir} (need >= 2 for a shuffled-caption control)")
if n < n_req:
    print(f"GAIN_MB_WARN only {n} val thumbs in {tdir}: using n={n} (asked {n_req})", flush=True)
ev = np.arange(n); caps = [cva[i][(i * 7) % len(cva[i])] for i in ev]; th = z["val"][ev]; perm = CE.derange(n, 10)
own = TD.thumb_bits(m, caps, th, dev, bs=100); sh = TD.thumb_bits(m, [caps[k] for k in perm], th, dev, bs=100)
nul = TD.thumb_bits(m, [""] * n, th, dev, bs=100)
r = {"ckpt": ckp, "n": n, "n_requested": n_req, "gain_vs_shuffled": TD.paired(sh - own), "gain_vs_null": TD.paired(nul - own), "own_bits_per_thumb": float(own.mean())}
Path(outp).write_text(json.dumps(r, indent=1)); print("GAIN_MB " + json.dumps(r), flush=True)
