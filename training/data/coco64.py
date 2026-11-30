#!/usr/bin/env python3
"""COCO 2017 -> packed data for the byte-level text-to-image COCO runs (2026-10-09).

Stored per image: JPEG draft decode -> resize short side to 72 (Lanczos) -> center crop 72x72 -> uint8 RGB.
  train72.npy (N_train, 72, 72, 3)   val72.npy (5000, 72, 72, 3)
  captions.json  {"train_ids": [...], "val_ids": [...], "train": [[caption, ...], ...], "val": [[...], ...]}
  splits.npz     train (indices into train72 used for training), hidden (train72 indices REMOVED: held-out colour+object
                 combos), noflip (bool per train72 row: a caption says left/right -> never h-flip), val_monitor (1,000 val72
                 indices, every eval), test (4,000 val72 indices, final eval only)
  manifest.json  counts, hidden pairs + counts, sha256 of every file, settings
Training takes a random 64x64 crop (+ guarded h-flip) of the 72x72 store on the GPU; eval uses the center crop [4:68, 4:68].
Captions: whitespace-normalised; captions over 128 UTF-8 bytes (0.18%) or with NUL/newline are dropped (no image loses all).
  python data/coco64.py pack --train-zip train2017.zip --val-zip val2017.zip --ann-dir annotations --out DIR [--limit N] [--workers 2]
  python data/coco64.py verify DIR        # recompute sha256 of every file against manifest.json
"""
from __future__ import annotations
import argparse, hashlib, io, json, re, sys, time, zipfile
from pathlib import Path
import numpy as np

import os as _os
RES = int(_os.environ.get("BYTE_RES", "64"))   # 2026-10-14: crop size (64 default, 128 for the 128 run); store = 9/8 x crop
S = RES * 9 // 8             # stored size (72 at 64, 144 at 128); file names stay train72/val72 (content = S x S)
C0 = (S - RES) // 2         # center-crop offset (4 at 64)
CAP_MAX = 128
HIDDEN_PAIRS = [("green", "bus"), ("blue", "train"), ("white", "horse"), ("red", "truck")]
COLOURS = ["red", "orange", "yellow", "green", "blue", "purple", "pink", "brown", "black", "white", "gray", "grey"]
FILES = ["train72.npy", "val72.npy", "captions.json", "splits.npz"]


def pair_re(c, o):
    return re.compile(r"\b" + c + r"\b(\s+\w+){0,2}\s+" + o + r"s?\b")


HIDDEN_RE = [(c, o, pair_re(c, o)) for c, o in HIDDEN_PAIRS]
LR_RE = re.compile(r"\b(left|right)\b")


def hidden_hits(caps):
    """Which hidden (colour, object) pairs any of these captions mention (lower-case, colour within 2 words before the noun)."""
    out = set()
    for c in caps:
        lc = c.lower()
        for col, obj, r in HIDDEN_RE:
            if r.search(lc):
                out.add(f"{col} {obj}")
    return out


def clean_caption(c):
    c = " ".join(str(c).split())
    b = c.encode("utf-8")
    if not c or len(b) > CAP_MAX or b"\x00" in b or b"\n" in b:
        return None
    return c


def load_img(fp, size=S):
    from PIL import Image
    im = Image.open(fp)
    im.draft("RGB", (size * 2, size * 2))
    im = im.convert("RGB")
    w, h = im.size; k = size / min(w, h)
    im = im.resize((max(size, round(w * k)), max(size, round(h * k))), Image.LANCZOS)
    w, h = im.size; l, t = (w - size) // 2, (h - size) // 2
    a = np.asarray(im.crop((l, t, l + size, t + size)), dtype=np.uint8)
    assert a.shape == (size, size, 3), a.shape
    return a


def center64(a72):
    """(..., 72, 72, 3) -> (..., 64, 64, 3) center crop."""
    return a72[..., C0:C0 + RES, C0:C0 + RES, :]


def sha256_file(p: Path):
    h = hashlib.sha256()
    with Path(p).open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 22), b""):
            h.update(chunk)
    return h.hexdigest()


# ------------------------------------------------------------------ packing (multiprocess, each worker opens the zip once)
_Z = None


def _init(zpath):
    global _Z
    _Z = zipfile.ZipFile(zpath)


def _work(job):
    out, n_total, start, names = job
    mm = np.lib.format.open_memmap(out, mode="r+")
    for k, n in enumerate(names):
        mm[start + k] = load_img(io.BytesIO(_Z.read(n)))
    mm.flush(); del mm
    return len(names)


def pack_images(zpath, names, out, workers):
    np.lib.format.open_memmap(out, mode="w+", dtype=np.uint8, shape=(len(names), S, S, 3)).flush()
    chunk = 500
    jobs = [(str(out), len(names), i, names[i:i + chunk]) for i in range(0, len(names), chunk)]
    t = time.time(); done = 0
    if workers <= 1:
        _init(zpath)
        for j in jobs:
            done += _work(j)
    else:
        import multiprocessing as mp
        with mp.get_context("fork").Pool(workers, initializer=_init, initargs=(zpath,)) as pool:
            for n in pool.imap_unordered(_work, jobs):
                done += n
                if done % 10000 < chunk:
                    print(f"  {Path(out).name}: {done}/{len(names)} ({time.time() - t:.0f}s)", flush=True)
    print(f"{Path(out).name}: {len(names)} images in {time.time() - t:.0f}s", flush=True)


def zip_names(zpath, limit=0):
    with zipfile.ZipFile(zpath) as z:
        names = sorted(n for n in z.namelist() if n.lower().endswith(".jpg"))
    return names[:limit] if limit else names


def load_caps(path):
    d = json.load(open(path))
    caps = {}
    raw = 0; dropped = 0
    for a in d["annotations"]:
        raw += 1
        c = clean_caption(a["caption"])
        if c is None:
            dropped += 1; continue
        caps.setdefault(int(a["image_id"]), []).append(c)
    return caps, raw, dropped


def pack(a):
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    ann = Path(a.ann_dir)
    tr_names = zip_names(a.train_zip, a.limit)
    va_names = zip_names(a.val_zip, a.val_limit if a.val_limit else (a.limit and min(a.limit, 5000)))
    tr_ids = [int(Path(n).stem) for n in tr_names]; va_ids = [int(Path(n).stem) for n in va_names]
    ct, raw_t, drop_t = load_caps(ann / "captions_train2017.json")
    cv, raw_v, drop_v = load_caps(ann / "captions_val2017.json")
    tr_caps = [ct.get(i, []) for i in tr_ids]; va_caps = [cv.get(i, []) for i in va_ids]
    if any(len(c) == 0 for c in tr_caps + va_caps):
        bad = [i for i, c in zip(tr_ids + va_ids, tr_caps + va_caps) if not c][:10]
        raise SystemExit(f"images without any usable caption: {bad}")
    pack_images(a.train_zip, tr_names, out / "train72.npy", a.workers)
    pack_images(a.val_zip, va_names, out / "val72.npy", a.workers)
    json.dump({"train_ids": tr_ids, "val_ids": va_ids, "train": tr_caps, "val": va_caps}, open(out / "captions.json", "w"))
    hits = [hidden_hits(c) for c in tr_caps]
    hidden = np.array([i for i, h in enumerate(hits) if h], np.int64)
    train = np.array([i for i, h in enumerate(hits) if not h], np.int64)
    noflip = np.array([any(LR_RE.search(c.lower()) for c in cs) for cs in tr_caps], bool)
    perm = np.random.RandomState(0).permutation(len(va_ids))
    nm = min(1000, len(va_ids) // 5) if len(va_ids) < 5000 else 1000
    val_monitor, test = np.sort(perm[:nm]).astype(np.int64), np.sort(perm[nm:]).astype(np.int64)
    np.savez(out / "splits.npz", train=train, hidden=hidden, noflip=noflip, val_monitor=val_monitor, test=test)
    per_pair = {f"{c} {o}": int(sum(f"{c} {o}" in h for h in hits)) for c, o in HIDDEN_PAIRS}
    val_pair = {f"{c} {o}": int(sum(f"{c} {o}" in hidden_hits(cs) for cs in va_caps)) for c, o in HIDDEN_PAIRS}
    man = {"version": 1, "created": time.strftime("%Y-%m-%dT%H:%M:%S%z"), "store_size": S, "crop": RES, "cap_max": CAP_MAX,
           "n_train_images": len(tr_ids), "n_val_images": len(va_ids), "limit": a.limit,
           "counts": {"train": int(len(train)), "hidden": int(len(hidden)), "val_monitor": int(len(val_monitor)), "test": int(len(test))},
           "hidden_pairs": [f"{c} {o}" for c, o in HIDDEN_PAIRS], "hidden_train_images_per_pair": per_pair,
           "val_images_per_hidden_pair": val_pair, "noflip_images": int(noflip.sum()),
           "captions": {"train_raw": raw_t, "train_dropped_over_128_bytes": drop_t, "val_raw": raw_v, "val_dropped": drop_v,
                        "train_kept_for_packed_images": int(sum(len(c) for c in tr_caps))},
           "sha256": {f: sha256_file(out / f) for f in FILES}}
    (out / "manifest.json").write_text(json.dumps(man, indent=1) + "\n")
    print(json.dumps({k: v for k, v in man.items() if k != "sha256"}, indent=1))
    return man


def verify(d):
    d = Path(d); man = json.loads((d / "manifest.json").read_text())
    bad = [f for f in FILES if sha256_file(d / f) != man["sha256"][f]]
    print("VERIFY", "OK" if not bad else f"BAD {bad}")
    return not bad


# ------------------------------------------------------------------ loader
class CocoData:
    """Prepared COCO data (memory-mapped). Images are (N, 72, 72, 3) uint8; use center64() / crops for 64x64."""
    def __init__(self, root):
        root = Path(root)
        self.root = root
        self.manifest = json.loads((root / "manifest.json").read_text())
        self.train72 = np.load(root / "train72.npy", mmap_mode="r")
        self.val72 = np.load(root / "val72.npy", mmap_mode="r")
        c = json.loads((root / "captions.json").read_text())
        self.cap_train, self.cap_val = c["train"], c["val"]
        self.train_ids, self.val_ids = c["train_ids"], c["val_ids"]
        sp = np.load(root / "splits.npz")
        self.splits = {k: sp[k] for k in sp.files}

    def val64(self, idx):
        """Center 64x64 crops of val images idx -> (n, 12288) uint8 (natural raster)."""
        return np.ascontiguousarray(center64(np.asarray(self.val72[np.asarray(idx)]))).reshape(len(idx), -1)

    def train64(self, idx):
        return np.ascontiguousarray(center64(np.asarray(self.train72[np.asarray(idx)]))).reshape(len(idx), -1)

    def val_caption(self, i, seed=0):
        """One fixed caption per val image (deterministic choice among its 5)."""
        cs = self.cap_val[int(i)]
        if not cs:   # 2026-11-29 crash fix: the train-bpd slice borrows cap_train, whose dropped mix slots have no captions -> null caption
            return ""
        return cs[(int(i) * 7 + seed) % len(cs)]


def main(argv=None):
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("pack")
    p.add_argument("--train-zip", required=True); p.add_argument("--val-zip", required=True); p.add_argument("--ann-dir", required=True)
    p.add_argument("--out", required=True); p.add_argument("--limit", type=int, default=0, help="first N train images (smoke)")
    p.add_argument("--val-limit", type=int, default=0); p.add_argument("--workers", type=int, default=2)
    v = sub.add_parser("verify"); v.add_argument("dir")
    a = ap.parse_args(argv)
    if a.cmd == "pack":
        pack(a)
    else:
        sys.exit(0 if verify(a.dir) else 1)


if __name__ == "__main__":
    main()
