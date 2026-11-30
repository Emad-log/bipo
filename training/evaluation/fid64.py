#!/usr/bin/env python3
"""FID at 64px: generated samples vs real COCO test images (center 64 crop of the 72px store), pytorch_fid InceptionV3 pool3
(images upsampled inside InceptionV3 as pytorch_fid does). Same protocol as the COCO main final eval (n_gen 1000 vs 4000 real:
FID 71.11, real-vs-real floor 22.97), so numbers are comparable ONLY at the same n_gen / n_real. Seeds of a cfg are pooled.
  python evaluation/fid64.py --dir RUN/samples --prefix final --cfgs 3 6 --seeds 1234 5678 --data DATA/coco --n-real 4000 --out RUN/eval/fid.json"""
import argparse, json, sys
from pathlib import Path
import numpy as np
import torch
sys.path.insert(0, str(Path(__file__).resolve().parent))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", required=True); ap.add_argument("--prefix", default="final")
    ap.add_argument("--cfgs", nargs="+", type=float, default=[3, 6]); ap.add_argument("--seeds", nargs="+", type=int, default=[1234])
    ap.add_argument("--data", required=True); ap.add_argument("--n-real", type=int, default=4000)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu"); ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--out")
    a = ap.parse_args(); torch.set_num_threads(a.threads)
    from coco_eval import inception_feats, fid_from_feats
    sp = np.load(Path(a.data) / "splits.npz"); v72 = np.load(Path(a.data) / "val72.npy", mmap_mode="r")
    te = np.sort(sp["test"])[: a.n_real]
    real = np.asarray(v72[te])[:, 4:68, 4:68]
    fr = inception_feats(real, a.device)
    res = {"n_real": int(len(real)), "fid": {}}
    h = len(fr) // 2
    if h >= 2:
        res["real_split_floor"] = fid_from_feats(fr[:h], fr[h:]); print(f"FID real-vs-real (two halves of {len(fr)}) {res['real_split_floor']:.2f}")
    for c in a.cfgs:
        g = np.concatenate([np.load(Path(a.dir) / f"samples-{a.prefix}-cfg{c:g}-s{s}.npz", allow_pickle=True)["images"] for s in a.seeds])
        f = fid_from_feats(inception_feats(g, a.device), fr)
        res["fid"][f"cfg{c:g}"] = {"fid": f, "n_gen": int(len(g))}
        print(f"FID cfg{c:g} n_gen {len(g)} vs n_real {len(real)}: {f:.2f}")
    if a.out:
        json.dump(res, open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()
