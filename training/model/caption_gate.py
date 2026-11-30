#!/usr/bin/env python3
"""Caption-gain gate on a warm B init (2026-11-05, big-run fix 3). Answers "does this S1 front actually make B read the caption?"
BEFORE any GPU-hours go into B. Teacher-forced on N COCO val_monitor images (fixed: the first N of splits["val_monitor"]), with the
warm B model (front copied from S1, random image path):
  bits(own caption) vs bits(empty caption) and vs bits(shuffled caption), over thumbnail + image (coco_eval.info_gain, paired CI).
The thumbnail is predicted by the copied front, so a working front shows a clear positive gain here; the random image path adds ~0.
PASS iff gain vs empty lo95 > 0 AND gain vs shuffled lo95 > 0 AND gain vs shuffled >= --min-bits.
Usage: python model/caption_gate.py WARM_B.pt COCO_DIR N OUT.json [--min-bits 4] [--bs 8]   -> exit 0 pass / 3 fail"""
from __future__ import annotations
import argparse, json, sys
from pathlib import Path
import numpy as np
import torch
HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent / "evaluation"), str(HERE.parent / "data")]
import hn_arch as HA  # noqa: E402
import coco_eval as CE  # noqa: E402
from coco64 import CocoData  # noqa: E402


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("ckpt"); ap.add_argument("coco"); ap.add_argument("n", type=int); ap.add_argument("out")
    ap.add_argument("--min-bits", type=float, default=4.0); ap.add_argument("--bs", type=int, default=8)
    a = ap.parse_args(argv)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ck = torch.load(a.ckpt, map_location="cpu", weights_only=False); s = ck["settings_t2i"]
    if str(s.get("arch", "")).startswith("hnet"):
        m = HA.build(12610, s["arch"], s["mb"])
    elif s.get("arch") == "hybblk":          # 2026-11-24 D: warm init from hn_warm --arch hybblk (info_gain feeds the full 12,609 bytes)
        import hybrid_block as HK
        m = HK.HybridBlock(12610, **s["mb"])
    else:                                    # arm A (hybrid) warm init from warm_hybrid_scratch
        import hybrid_byte as HB
        m = HB.HybridByte(12610, **s["mb"])
    m.load_state_dict({k: v.float() for k, v in ck["model"].items()}); m.to(dev).eval()
    d = CocoData(Path(a.coco)); vm = np.asarray(d.splits["val_monitor"]); sel = np.sort(vm[:min(a.n, len(vm))])
    ig = CE.info_gain(m, d, sel, dev, a.bs, thumb=int(s.get("thumb", 8)))
    ok = ig["gain_bits_null_lo95"] > 0 and ig["gain_bits_shuffled_lo95"] > 0 and ig["gain_bits_shuffled"] >= a.min_bits
    r = {"ckpt": a.ckpt, "n": int(len(sel)), "pass": bool(ok), "min_bits_vs_shuffled": a.min_bits,
         "gain_bits_vs_empty": ig["gain_bits_null"], "gain_bits_vs_empty_lo95": ig["gain_bits_null_lo95"],
         "gain_bits_vs_shuffled": ig["gain_bits_shuffled"], "gain_bits_vs_shuffled_lo95": ig["gain_bits_shuffled_lo95"],
         "image_only_gain_vs_empty": ig["gain_bits_null_image_only"], "thumb_bits_per_byte": ig.get("thumb_bits_per_byte"),
         "image_bits_per_dim": ig["image_bits_per_dim"],
         "rule": "pass iff gain vs empty lo95 > 0 and gain vs shuffled lo95 > 0 and gain vs shuffled >= min_bits (bits per image, thumb+image)"}
    Path(a.out).write_text(json.dumps(r, indent=1))
    print("CAPTION_GATE " + ("PASS " if ok else "FAIL ") + json.dumps(r), flush=True)
    return 0 if ok else 3


if __name__ == "__main__":
    sys.exit(main())
