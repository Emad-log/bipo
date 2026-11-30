#!/usr/bin/env python3
"""CC3M (pixparse/cc3m-wds, public HF webdataset, 512px short side) -> COCO-format 72x72 store MIXED with COCO train (2026-10-13).
Same per-image pipeline as data/coco64.py (JPEG draft decode, Lanczos short side 72, center crop 72) and the same caption rule
(clean_caption: <=128 UTF-8 bytes, no NUL/newline). CC3M captions that mention a COCO HIDDEN colour+object pair are dropped
(keeps the held-out pair probe clean). noflip = caption says left/right. Val / val_monitor / test / hidden = COCO's, unchanged.
Output dir: train72.npy (COCO train rows first, then CC3M), val72.npy (copy), captions.json, splits.npz, manifest.json (+cc3m stats).
Shards are streamed (download -> decode -> delete).
2026-11-05: --cc3m-val N holds the LAST N CC3M rows (from the last shards) out of the train split into splits["cc3m_val"] (indices into
train72, never trained on), so the trainer can log a CC3M val bpd next to COCO's (COCO is 5.6% of the mix). Default 1024 (capped at
10% of the CC3M rows); 0 = old behaviour."""
from __future__ import annotations
import argparse, io, json, os, subprocess, sys, tarfile, time, hashlib, shutil
from multiprocessing import Pool
from pathlib import Path
import numpy as np
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "data"))
import coco64 as C  # noqa: E402
URL = os.environ.get("CC3M_URL", "https://huggingface.co/datasets/pixparse/cc3m-wds/resolve/main/cc3m-train-{:04d}.tar")  # CC3M_URL override (CPU smoke uses file:// fake shards)


def shard(args):
    i, tmp = args
    out = Path(tmp) / f"s{i:04d}.npz"
    if out.exists():
        return str(out)
    tp = Path(tmp) / f"s{i:04d}.tar"
    for a in range(5):
        r = subprocess.run(["curl", "-sfL", "--retry", "5", "-o", str(tp), URL.format(i)])
        if r.returncode == 0:
            break
        time.sleep(5)
    else:
        return None
    imgs, caps, bad = [], [], 0
    cur = {}
    with tarfile.open(tp) as t:
        for m in t:
            if not m.isfile():
                continue
            k, ext = m.name.rsplit(".", 1)
            if ext in ("jpg", "txt"):
                cur.setdefault(k, {})[ext] = t.extractfile(m).read()
                d = cur[k]
                if "jpg" in d and "txt" in d:
                    del cur[k]
                    c = C.clean_caption(d["txt"].decode("utf-8", "ignore"))
                    if c is None or any(r.search(c.lower()) for _, _, r in C.HIDDEN_RE):
                        bad += 1; continue
                    try:
                        imgs.append(C.load_img(io.BytesIO(d["jpg"]), C.S)); caps.append(c)
                    except Exception:
                        bad += 1
    tp.unlink()
    np.savez(out.with_suffix(".tmp.npz"), imgs=np.stack(imgs), caps=np.array(caps, dtype=object), bad=bad)
    os.replace(out.with_suffix(".tmp.npz"), out)
    return str(out)


def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 24), b""):
            h.update(b)
    return h.hexdigest()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--coco", required=True); ap.add_argument("--out", required=True); ap.add_argument("--tmp", required=True)
    ap.add_argument("--shards", type=int, default=400); ap.add_argument("--workers", type=int, default=0)
    ap.add_argument("--cc3m-val", type=int, default=1024)
    a = ap.parse_args(); out = Path(a.out); out.mkdir(parents=True, exist_ok=True); Path(a.tmp).mkdir(parents=True, exist_ok=True)
    t0 = time.time(); w = a.workers or min(48, max(4, (os.cpu_count() or 8) - 2))
    with Pool(w) as p:
        files = []
        for k, f in enumerate(p.imap(shard, [(i, a.tmp) for i in range(a.shards)])):
            files.append(f)
            if k % 20 == 0:
                print(f"PREP shard {k}/{a.shards} {time.time() - t0:.0f}s", flush=True)
    files = [f for f in files if f]
    print(f"PREP decoded {len(files)} shards in {time.time() - t0:.0f}s", flush=True)
    co = C.CocoData(Path(a.coco))
    n_cc = 0; nbad = 0
    for f in files:
        z = np.load(f, allow_pickle=True); n_cc += len(z["caps"]); nbad += int(z["bad"])
    Nc = len(co.train72)
    arr = np.lib.format.open_memmap(out / "train72.npy.tmp", mode="w+", dtype=np.uint8, shape=(Nc + n_cc, C.S, C.S, 3))
    for b in range(0, Nc, 20000):
        e = min(Nc, b + 20000); arr[b:e] = co.train72[b:e]
    caps = list(co.cap_train); j = Nc
    for f in files:
        z = np.load(f, allow_pickle=True); n = len(z["caps"])
        arr[j:j + n] = z["imgs"]; caps += [[str(c)] for c in z["caps"]]; j += n
    arr.flush(); del arr; os.replace(out / "train72.npy.tmp", out / "train72.npy")
    shutil.copy(Path(a.coco) / "val72.npy", out / "val72.npy")
    cj = json.loads((Path(a.coco) / "captions.json").read_text())
    cj["train"] = caps; cj["train_ids"] = list(cj["train_ids"]) + [f"cc3m-{k}" for k in range(n_cc)]
    (out / "captions.json").write_text(json.dumps(cj))
    sp = dict(np.load(Path(a.coco) / "splits.npz"))
    nv = min(a.cc3m_val, n_cc // 10) if a.cc3m_val > 0 else 0
    cc_idx = np.arange(Nc, Nc + n_cc - nv)
    sp["train"] = np.concatenate([sp["train"], cc_idx])
    sp["cc3m_val"] = np.arange(Nc + n_cc - nv, Nc + n_cc)      # held out: in train72 (and captions), NOT in sp["train"]
    sp["noflip"] = np.concatenate([sp["noflip"], np.array([bool(C.LR_RE.search(c[0].lower())) for c in caps[Nc:]])])
    np.savez(out / "splits.npz", **sp)
    man = json.loads((Path(a.coco) / "manifest.json").read_text())
    man["mix"] = {"coco_train_rows": Nc, "cc3m_rows": n_cc, "cc3m_dropped": nbad, "cc3m_shards": len(files), "cc3m_val_rows": int(nv), "source": URL,
                  "seconds": round(time.time() - t0)}
    man["counts"]["train"] = int(len(sp["train"]))
    man["sha256"] = {f: sha(out / f) for f in ("train72.npy", "val72.npy", "captions.json", "splits.npz")}
    (out / "manifest.json").write_text(json.dumps(man, indent=1))
    print("PREP_DONE " + json.dumps(man["mix"]), flush=True)


if __name__ == "__main__":
    main()
