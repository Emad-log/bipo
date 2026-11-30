#!/usr/bin/env python3
"""Caption -> 8x8 thumbnail learnability diagnostic: pack thumbnails from the COCO 72x72 store (numpy only, Mirror).
train: splits["train"] rows (hidden colour+object pairs already removed), 9 crop offsets (0/4/8 in y and x) -> (N, 9, 192) uint8
val:   val_monitor + test rows, center crop (offset 4) -> (M, 192) uint8. Thumbnail = area mean of 8x8 blocks, round half up
(identical to t2i_core.thumbnail). Flip is done at train time on the 8x8 grid (exact: blocks align).
Usage: python3 data/thumbdiag_pack.py ~/byte-data/coco/packed ~/byte-data/coco/thumbdiag"""
import json, sys, hashlib
from pathlib import Path
import numpy as np

def thumb(a64):                      # (n, 64, 64, 3) -> (n, 192)
    x = a64.reshape(len(a64), 8, 8, 8, 8, 3).astype(np.int64).sum((2, 4))
    return ((x + 32) // 64).astype(np.uint8).reshape(len(a64), 192)

def main(src, dst):
    src, dst = Path(src), Path(dst); dst.mkdir(parents=True, exist_ok=True)
    tr72 = np.load(src / "train72.npy", mmap_mode="r"); va72 = np.load(src / "val72.npy", mmap_mode="r")
    sp = np.load(src / "splits.npz"); caps = json.loads((src / "captions.json").read_text())
    tr = sp["train"]; va = np.concatenate([sp["val_monitor"], sp["test"]])
    offs = [(oy, ox) for oy in (0, 4, 8) for ox in (0, 4, 8)]
    out = np.zeros((len(tr), 9, 192), np.uint8)
    for b in range(0, len(tr), 4096):
        blk = np.asarray(tr72[tr[b:b + 4096]])
        for k, (oy, ox) in enumerate(offs):
            out[b:b + 4096, k] = thumb(blk[:, oy:oy + 64, ox:ox + 64])
    vth = thumb(np.asarray(va72[va])[:, 4:68, 4:68])
    np.savez(dst / "thumbs.npz", train=out, val=vth, noflip=sp["noflip"][tr], n_val_monitor=len(sp["val_monitor"]))
    json.dump({"train": [caps["train"][int(i)] for i in tr], "val": [caps["val"][int(i)] for i in va]}, open(dst / "caps.json", "w"))
    man = {f: hashlib.sha256((dst / f).read_bytes()).hexdigest() for f in ("thumbs.npz", "caps.json")}
    (dst / "manifest.json").write_text(json.dumps({"sha256": man, "train": len(tr), "val": len(va)}, indent=1))
    print("PACK_OK", len(tr), len(va), {f: (dst / f).stat().st_size for f in man})

if __name__ == "__main__":
    main(*sys.argv[1:3])
