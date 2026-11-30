#!/usr/bin/env python3
"""Content (not byte) fingerprints of the COCO pack files (review n3): the fresh pack on a VM is re-packed, so raw-byte sha256 of captions.json / splits.npz can differ
(npy header, json writer, zip metadata) with identical content. Canonical form: captions.json -> json.loads -> sorted-key compact dump; splits.npz -> per array (sorted
names) dtype + shape + sha256 of the C-contiguous values. Reference = the October pack (the one the flat COCO-main model trained on); make_ref() refuses to write it unless
the raw sha256 of the October files equals the flat checkpoint's own data_manifest.
   python evaluation/pack_canon.py print DIR            canonical hashes of DIR
   python evaluation/pack_canon.py make-ref OCT_DIR FLAT_CKPT OUT.json"""
import hashlib, json, sys
from pathlib import Path
import numpy as np


def canon_captions(p):
    obj = json.loads(Path(p).read_text())
    return hashlib.sha256(json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=True).encode()).hexdigest()


def canon_splits(p):
    z = np.load(p, allow_pickle=False); h = hashlib.sha256()
    for k in sorted(z.files):
        a = np.ascontiguousarray(z[k]); h.update(f"{k}|{a.dtype.str}|{a.shape}|".encode()); h.update(a.tobytes())
    return h.hexdigest()


def canon_dir(d):
    d = Path(d); return {"captions.json": canon_captions(d / "captions.json"), "splits.npz": canon_splits(d / "splits.npz")}


def raw_sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 22), b""):
            h.update(b)
    return h.hexdigest()


def make_ref(octdir, ckpt, out):
    import torch
    man = torch.load(ckpt, map_location="cpu", weights_only=False).get("data_manifest")
    assert man, "the flat checkpoint has no data_manifest"
    for f in ("captions.json", "splits.npz"):
        assert man.get(f), f"flat data_manifest has no {f}; keys {sorted(man)}"
        assert raw_sha(Path(octdir) / f) == man[f], f"{f}: the October pack does not match the flat checkpoint's data_manifest"
    ref = {"source": "October COCO pack vs flat COCO-main data_manifest (raw sha256 verified equal at creation)", "flat_manifest_keys": sorted(man),
           "canonical": canon_dir(octdir), "raw_sha256_from_manifest": {f: man[f] for f in ("captions.json", "splits.npz")}}
    Path(out).write_text(json.dumps(ref, indent=1) + "\n"); print(json.dumps(ref, indent=1))


if __name__ == "__main__":
    if sys.argv[1] == "print": print(json.dumps(canon_dir(sys.argv[2]), indent=1))
    elif sys.argv[1] == "make-ref": make_ref(*sys.argv[2:5])
