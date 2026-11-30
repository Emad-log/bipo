#!/usr/bin/env python3
"""Locked eval for ONE scaling point (2026-11-19). Same protocol for every point and for the flat COCO-main rescoring:
  captions   = first N test images of splits['test'] (caption 0), identical file for every run (evalset-final-cfg*.json),
  R@1/R@5    = CLIP ViT-B/32 32-way caption retrieval (cfg_compare.py: same distractors for every cfg/run), real-photo ceiling on the same captions,
  FID        = N generated vs the 4000 test reference images (center 64 crop), InceptionV3 pool3 (pytorch_fid), floor = the same N REAL TRAIN
               images vs the same reference (mean of 3 draws), plus a 20-resample bootstrap SE over the generated images,
  every cfg that was sampled is reported (no best-of picking, no cfg chosen here).
  python evaluation/score_point.py --dir RUN/samples --data DATA/coco --label c1 --cfgs 3 6 --seeds 1234 --out RUN/eval/point.json"""
import argparse, json, os, subprocess, sys
from pathlib import Path
import numpy as np
import torch
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", required=True); ap.add_argument("--data", required=True); ap.add_argument("--label", required=True)
    ap.add_argument("--prefix", default="final"); ap.add_argument("--cfgs", nargs=2, type=float, default=[3, 6])
    ap.add_argument("--seeds", nargs="+", type=int, default=[1234]); ap.add_argument("--n-real", type=int, default=4000)
    ap.add_argument("--boot", type=int, default=20); ap.add_argument("--floor-draws", type=int, default=3)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu"); ap.add_argument("--out", required=True)
    ap.add_argument("--images", type=int, default=0, help="training images behind this point (gate C axis)")
    ap.add_argument("--evalset", help="evalset-final-cfg3.json (exact val rows for the real-photo ceiling)")
    ap.add_argument("--k3pre", help="train/K3PRE.json of the run (its ok flag goes into the point; flat model: omit)")
    ap.add_argument("--expect-manifest-ckpt", help="the flat COCO-main checkpoint: its data_manifest (sha256 of the pack the model trained on) is compared with --data")
    a = ap.parse_args()
    out = Path(a.out); out.parent.mkdir(parents=True, exist_ok=True)
    cc = out.parent / f"cfg-compare-{a.label}.json"
    r = subprocess.run([sys.executable, str(HERE / "cfg_compare.py"), "--dir", a.dir, "--prefix", a.prefix, "--cfgs", *map(str, a.cfgs),
                        "--seeds", *map(str, a.seeds), "--real", a.data, "--out", str(cc), "--device", a.device] + (["--evalset", a.evalset] if a.evalset else []),
                       capture_output=True, text=True)
    print(r.stdout[-1500:]); assert r.returncode == 0, r.stderr[-1500:]
    ccj = json.load(open(cc))
    from coco_eval import inception_feats, fid_from_feats
    sp = np.load(Path(a.data) / "splits.npz"); v72 = np.load(Path(a.data) / "val72.npy", mmap_mode="r")
    te = np.sort(sp["test"])[: a.n_real]
    fr = inception_feats(np.asarray(v72[te])[:, 4:68, 4:68], a.device)
    import hashlib
    def sha_file(p):
        h = hashlib.sha256()
        with open(p, "rb") as f:
            for b in iter(lambda: f.read(1 << 22), b""):
                h.update(b)
        return h.hexdigest()
    z0 = np.load(Path(a.dir) / f"samples-{a.prefix}-cfg{a.cfgs[0]:g}-s{a.seeds[0]}.npz", allow_pickle=True)
    k3 = "absent"
    if a.k3pre and Path(a.k3pre).exists():
        k3 = bool(json.load(open(a.k3pre)).get("ok", True))
    # review #23: fingerprints of everything the comparison relies on (gates.py refuses to compare points whose fingerprints differ)
    inputs = {"captions_sha": hashlib.sha256("\n".join(str(c) for c in z0["captions"]).encode()).hexdigest(), "splits_sha": sha_file(Path(a.data) / "splits.npz"),
              "val72_sha": sha_file(Path(a.data) / "val72.npy"), "k3pre_ok": k3,
              "train72_head_sha": hashlib.sha256(np.ascontiguousarray(np.load(Path(a.data) / "train72.npy", mmap_mode="r")[:2000]).tobytes()).hexdigest()}
    dm = None
    if a.expect_manifest_ckpt:    # review n3: was the flat model trained on THIS pack's captions + split? CONTENT is compared (canonical json / per-array hashes
        # against the October pack's reference, flat_pack_canon.json, which was only written after the October files matched the flat model's own data_manifest
        # byte for byte), never raw bytes of a re-packed file. The image arrays may differ by resize library and are not compared. Missing manifest / keys -> {} (gate A: NO_VERDICT)
        import pack_canon as PC
        man = torch.load(a.expect_manifest_ckpt, map_location="cpu", weights_only=False).get("data_manifest") or {}
        ref = json.load(open(os.environ.get("SCALE_PACK_REF") or HERE / "flat_pack_canon.json"))   # env: cpu smoke only
        assert (not man) or all(ref["raw_sha256_from_manifest"].get(f) == man.get(f) for f in ("captions.json", "splits.npz")), \
            "this flat checkpoint's data_manifest is not the one flat_pack_canon.json was made from"
        cur = PC.canon_dir(a.data)
        dm = {f: cur[f] == ref["canonical"][f] for f in ("captions.json", "splits.npz")} if man else {}
    inputs["data_vs_flat_ckpt"] = dm
    res = {"label": a.label, "n_real": int(len(te)), "cfgs": {}, "protocol": "score_point v2", "images": int(a.images), "inputs": inputs}
    tr72 = np.load(Path(a.data) / "train72.npy", mmap_mode="r")
    for c in a.cfgs:
        g = np.concatenate([np.load(Path(a.dir) / f"samples-{a.prefix}-cfg{c:g}-s{s}.npz", allow_pickle=True)["images"] for s in a.seeds])
        fg = inception_feats(g, a.device); f = float(fid_from_feats(fg, fr)); n = len(g)
        rng = np.random.RandomState(1)
        boots = [float(fid_from_feats(fg[rng.randint(0, n, n)], fr)) for _ in range(a.boot)] if a.boot else []
        floors = []
        for k in range(a.floor_draws):
            ix = np.sort(np.random.RandomState(100 + k).choice(len(tr72), min(n, len(tr72)), replace=False))
            floors.append(float(fid_from_feats(inception_feats(np.asarray(tr72[ix])[:, 4:68, 4:68], a.device), fr)))
        per = f"cfg{c:g}"
        res["cfgs"][per] = {"fid": f, "n_gen": int(n), "fid_boot_se": float(np.std(boots)) if boots else None,
                            "fid_floor_same_n": float(np.mean(floors)), "fid_floor_draws": floors,
                            "r1": ccj["pooled"]["R@1"][per], "r5": ccj["pooled"]["R@5"][per], "k": ccj["k"], "chance_r1": ccj["chance_r1"]}
    res["n_prompts"] = ccj["n"]; res["real_r1"] = ccj.get("real", {}).get("R@1"); res["real_r5"] = ccj.get("real", {}).get("R@5")
    res["cfg_pooled_diff_r1"] = ccj["pooled"]["R@1"]
    json.dump(res, open(out, "w"), indent=1, default=float); print(json.dumps(res, default=float)[:1500])


if __name__ == "__main__":
    main()
