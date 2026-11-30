#!/usr/bin/env python3
"""3dshapes (DeepMind, Apache-2.0) -> caption + 64x64 RGB byte dataset for the byte-level text-to-image run (Option S).

Source: https://github.com/google-deepmind/3d-shapes  (3dshapes.h5, 480,000 images, 64x64x3, full factorial)
Factors (h5 order, index varies fastest on the right):
  floor_hue(10) wall_hue(10) object_hue(10) scale(8) shape(4) orientation(15)
Captions are generated from the labels with randomised templates, synonyms, optional clauses and word order,
so the model has to read the text (no fixed slots). Eval uses one canonical template.

Held-out combinations (never in training, used for the compositional / word-swap tests):
  tier "pair"   : 4 (object colour, shape) pairs, never seen in ANY room: red cube, yellow cylinder, blue sphere, purple capsule
  tier "triple" : 30 random (object colour, floor colour, wall colour) triples (all shapes/sizes/views), seed 0
  "val"         : 2,000 random images whose combos ARE seen in training (in-distribution comparison)
Files written to OUT (prepare):
  images.u8      raw uint8, N x 12288 (row-major 64x64x3 RGB), h5 order       (~5.9 GB for the full set)
  factors.npy    int8 (N, 6) factor indices
  splits.npz     train / val / heldout_pair / heldout_triple index arrays (int32, into images.u8)
  manifest.json  source sha256, counts, holdouts, vocab, split sha256
CLI:
  python data/shapes3d.py prepare --out DIR [--h5 PATH | --download] [--subset N]
  python data/shapes3d.py captions [--n 20]        # print example captions
"""
from __future__ import annotations
import argparse, hashlib, json, sys, time, urllib.request
from pathlib import Path
import numpy as np

URL = "https://storage.googleapis.com/3d-shapes/3dshapes.h5"
H5_SHA256 = "0a0f6ed98baff276a50f3a081a7434d788da63cb135a98189b2a5b5769be1785"   # measured 2026-10-07
H5_BYTES = 267_573_662
FACTORS = ("floor", "wall", "object", "scale", "shape", "orientation")
SIZES = (10, 10, 10, 8, 4, 15)
N_ALL = int(np.prod(SIZES))           # 480,000
IMG = 64
IMG_BYTES = IMG * IMG * 3             # 12,288

# hue index h -> HSV hue h*36 deg (checked on a contact sheet)
HUES = ("red", "orange", "yellow", "green", "mint", "cyan", "blue", "indigo", "purple", "pink")
HUE_SYN = {"red": ["scarlet"], "green": ["lime"], "mint": ["emerald"], "cyan": ["aqua", "turquoise"],
           "blue": ["azure"], "indigo": ["deep blue"], "purple": ["violet"], "pink": ["magenta"]}
SHAPES = ("cube", "cylinder", "sphere", "capsule")
SHAPE_SYN = {"cube": ["block", "box"], "sphere": ["ball"], "capsule": ["pill"]}
SIZE_WORDS = ("tiny", "tiny", "small", "small", "medium", "medium", "large", "large")   # 8 scales -> 4 words
SIZE_BIN = (0, 0, 1, 1, 2, 2, 3, 3)
SIZE_SYN = {"large": ["big"], "medium": ["medium-sized"], "tiny": ["very small"]}
VIEW_WORDS = ("seen from the left", "seen from the front", "seen from the right")      # orientation 0-4 / 5-9 / 10-14

HOLDOUT_PAIRS = ((0, 0), (2, 1), (6, 2), (8, 3))      # (object hue, shape): red cube, yellow cylinder, blue sphere, purple capsule
N_HOLDOUT_TRIPLES = 30
N_VAL = 2000
SPLIT_SEED = 0


def factors_of(idx):
    idx = np.asarray(idx, dtype=np.int64)
    out = np.zeros(idx.shape + (6,), dtype=np.int64)
    r = idx.copy()
    for j in range(5, -1, -1):
        out[..., j] = r % SIZES[j]; r //= SIZES[j]
    return out


def index_of(f):
    f = np.asarray(f, dtype=np.int64)
    i = np.zeros(f.shape[:-1], dtype=np.int64)
    for j in range(6):
        i = i * SIZES[j] + f[..., j]
    return i


def holdout_triples():
    rng = np.random.RandomState(SPLIT_SEED)
    all_t = [(o, fl, w) for o in range(10) for fl in range(10) for w in range(10)]
    pick = rng.choice(len(all_t), N_HOLDOUT_TRIPLES, replace=False)
    return tuple(sorted(all_t[k] for k in pick))


def make_splits(f_all):
    """f_all: (N, 6) factor indices for the images present. Returns dict of index arrays (into f_all)."""
    pairs, triples = set(HOLDOUT_PAIRS), set(holdout_triples())
    is_pair = np.array([(o, s) in pairs for o, s in zip(f_all[:, 2], f_all[:, 4])])
    is_tri = np.array([(o, fl, w) in triples for o, fl, w in zip(f_all[:, 2], f_all[:, 0], f_all[:, 1])]) & ~is_pair
    rest = np.flatnonzero(~is_pair & ~is_tri)
    rng = np.random.RandomState(SPLIT_SEED + 1)
    val = np.sort(rng.choice(rest, min(N_VAL, max(1, len(rest) // 20)), replace=False))
    train = np.setdiff1d(rest, val)
    return {"train": train.astype(np.int32), "val": val.astype(np.int32),
            "heldout_pair": np.flatnonzero(is_pair).astype(np.int32), "heldout_triple": np.flatnonzero(is_tri).astype(np.int32)}


# ---------------------------------------------------------------- captions
def _w(rng, word, syn, p=0.25):
    alts = syn.get(word)
    return rng.choice(alts) if alts and rng.random() < p else word


def _a(phrase):
    return ("an " if phrase[0] in "aeiou" else "a ") + phrase


def caption(f, rng=None, canonical=False):
    """f = 6 factor indices. canonical=True -> fixed eval template (colour, shape, size, floor, wall; no view)."""
    fl, wa, ob, sc, sh, orr = (int(v) for v in f)
    if canonical:
        return f"{_a(SIZE_WORDS[sc] + ' ' + HUES[ob] + ' ' + SHAPES[sh])} on {_a(HUES[fl])} floor with {HUES[wa]} walls"
    rng = rng or np.random.default_rng()
    C, F_, W = _w(rng, HUES[ob], HUE_SYN), _w(rng, HUES[fl], HUE_SYN), _w(rng, HUES[wa], HUE_SYN)
    S = _w(rng, SHAPES[sh], SHAPE_SYN)
    Z = _w(rng, SIZE_WORDS[sc], SIZE_SYN) if rng.random() < 0.6 else None
    V = VIEW_WORDS[orr // 5] if rng.random() < 0.25 else None
    obj = ((Z + " ") if Z else "") + C + " " + S
    floor_on, wall_on = rng.random() > 0.08, rng.random() > 0.08          # sometimes leave the room underspecified
    t = int(rng.integers(7))
    room = []
    if t == 0:
        s = _a(obj)
        if floor_on and wall_on:
            s += f" in a room with {W} walls and {_a(F_)} floor"
        elif floor_on:
            s += f" on {_a(F_)} floor"
        elif wall_on:
            s += f" in front of {_a(W)} wall"
    elif t == 1:
        if floor_on: room.append(f"{F_} floor")
        if wall_on: room.append(f"{W} walls")
        if rng.random() < 0.5: room.reverse()
        s = ", ".join(room + [obj])
    elif t == 2:
        s = _a(obj) + (f" on {_a(F_)} floor" if floor_on else "") + (f" in front of {_a(W)} wall" if wall_on else "")
    elif t == 3:
        parts = ([f"{W} walls."] if wall_on else []) + ([f"{F_} floor."] if floor_on else [])
        if rng.random() < 0.5: parts.reverse()
        s = " ".join(parts + [_a(obj) + "."])
    elif t == 4:
        s = "there is " + _a(obj)
        if floor_on or wall_on:
            bits = ([f"the floor is {F_}"] if floor_on else []) + ([f"the walls are {W}"] if wall_on else [])
            s += "; " + " and ".join(bits)
    elif t == 5:
        bits = ([f"the walls are {W}"] if wall_on else []) + ([f"the floor is {F_}"] if floor_on else [])
        s = ", ".join(bits + [f"and the {S} is {C}" if bits else f"the {S} is {C}"])
        if Z: s += f" and {Z}"
    else:
        s = _a(obj) + (f", {F_} floor" if floor_on else "") + (f", {W} walls" if wall_on else "")
    if V:
        s = s.rstrip(".") + ", " + V
    if rng.random() < 0.3:
        s = s[0].upper() + s[1:]
    return s


MAX_CAPTION_BYTES = 128


# ---------------------------------------------------------------- prepare
def sha256_file(p: Path):
    h = hashlib.sha256()
    with open(p, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 22), b""):
            h.update(chunk)
    return h.hexdigest()


def download(dst: Path):
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.exists() and dst.stat().st_size == H5_BYTES and sha256_file(dst) == H5_SHA256:
        return dst
    tmp = dst.with_suffix(".partial")
    t = time.time()
    with urllib.request.urlopen(URL, timeout=120) as r, open(tmp, "wb") as fh:
        while True:
            b = r.read(1 << 22)
            if not b:
                break
            fh.write(b)
    got = sha256_file(tmp)
    if got != H5_SHA256:
        tmp.unlink(); raise SystemExit(f"sha256 mismatch for 3dshapes.h5: {got}")
    tmp.rename(dst)
    print(f"downloaded {dst} in {time.time() - t:.0f}s", flush=True)
    return dst


def prepare(h5: Path, out: Path, subset: int = 0):
    import h5py
    out.mkdir(parents=True, exist_ok=True)
    src_sha = sha256_file(h5)
    f = h5py.File(h5, "r")
    lab = f["labels"][:]
    fac = np.stack([np.rint(lab[:, 0] * 10), np.rint(lab[:, 1] * 10), np.rint(lab[:, 2] * 10),
                    np.rint((lab[:, 3] - 0.75) / (0.5 / 7)), lab[:, 4], np.rint((lab[:, 5] + 30) / (60 / 14))], 1).astype(np.int64)
    assert (fac.min(0) >= 0).all() and (fac.max(0) == np.array(SIZES) - 1).all()
    assert (index_of(fac) == np.arange(len(fac))).all(), "h5 order is not the documented factorial order"
    keep = np.arange(len(fac))
    if subset:
        rng = np.random.RandomState(123)                      # smoke tests: random subset, splits keep their meaning
        keep = np.sort(rng.choice(len(fac), subset, replace=False))
    imgs = np.lib.format.open_memmap if False else None
    mm = np.memmap(out / "images.u8", dtype=np.uint8, mode="w+", shape=(len(keep), IMG_BYTES))
    t = time.time()
    CH = 15000
    for s in range(0, N_ALL, CH):
        sel = keep[(keep >= s) & (keep < s + CH)]
        if len(sel) == 0:
            continue
        block = f["images"][s:s + CH]
        dst = np.searchsorted(keep, sel)
        mm[dst] = block[sel - s].reshape(len(sel), -1)
    mm.flush(); del mm
    f_keep = fac[keep]
    np.save(out / "factors.npy", f_keep.astype(np.int8))
    sp = make_splits(f_keep)
    np.savez(out / "splits.npz", **sp)
    caps = [len(caption(f_keep[i], np.random.default_rng(i)).encode()) for i in range(0, len(keep), max(1, len(keep) // 5000))]
    can = max(len(caption(fr, canonical=True).encode()) for fr in f_keep[:: max(1, len(keep) // 5000)])
    split_sha = hashlib.sha256(b"".join(np.ascontiguousarray(sp[k]).tobytes() for k in sorted(sp))).hexdigest()
    man = {"source": URL, "license": "Apache-2.0 (DeepMind 3dshapes)", "h5_sha256": src_sha, "subset": subset,
           "n_images": int(len(keep)), "image_bytes": IMG_BYTES, "factors": FACTORS, "sizes": SIZES,
           "hues": HUES, "shapes": SHAPES, "size_words": SIZE_WORDS, "view_words": VIEW_WORDS,
           "holdout_pairs": [[HUES[o], SHAPES[s]] for o, s in HOLDOUT_PAIRS],
           "holdout_triples": [[HUES[o], HUES[fl], HUES[w]] for o, fl, w in holdout_triples()],
           "counts": {k: int(len(v)) for k, v in sp.items()}, "split_sha256": split_sha,
           "caption_bytes_sampled": {"max": int(max(caps)), "mean": round(float(np.mean(caps)), 1), "canonical_max": int(can)},
           "prepared_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"), "seconds": round(time.time() - t, 1)}
    assert man["caption_bytes_sampled"]["max"] <= MAX_CAPTION_BYTES
    (out / "manifest.json").write_text(json.dumps(man, indent=1) + "\n")
    print(json.dumps(man["counts"]), "caption bytes", man["caption_bytes_sampled"], f"{man['seconds']}s", flush=True)
    return man


class ShapesData:
    """Memory-mapped prepared dataset."""
    def __init__(self, root: Path):
        root = Path(root)
        self.manifest = json.loads((root / "manifest.json").read_text())
        n = self.manifest["n_images"]
        self.images = np.memmap(root / "images.u8", dtype=np.uint8, mode="r", shape=(n, IMG_BYTES))
        self.factors = np.load(root / "factors.npy").astype(np.int64)
        sp = np.load(root / "splits.npz")
        self.splits = {k: sp[k].astype(np.int64) for k in sp.files}


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("prepare"); p.add_argument("--out", required=True); p.add_argument("--h5")
    p.add_argument("--download", action="store_true"); p.add_argument("--subset", type=int, default=0)
    c = sub.add_parser("captions"); c.add_argument("--n", type=int, default=20)
    a = ap.parse_args()
    if a.cmd == "captions":
        rng = np.random.default_rng(0)
        lens = []
        for i in range(20000):
            f = factors_of(rng.integers(N_ALL)); s = caption(f, rng); lens.append(len(s.encode()))
            if i < a.n:
                print(f"{s!r}   <- canonical: {caption(f, canonical=True)!r}")
        print("bytes: max", max(lens), "mean", round(float(np.mean(lens)), 1))
        return
    out = Path(a.out)
    h5 = Path(a.h5) if a.h5 else out / "3dshapes.h5"
    if a.download:
        download(h5)
    prepare(h5, out, a.subset)


if __name__ == "__main__":
    main()
