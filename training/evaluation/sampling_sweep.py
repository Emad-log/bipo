#!/usr/bin/env python3
"""Sampling-settings sweep on the finished COCO main checkpoint (no training).
Per setting: 16 demo captions + N test captions (the first N of final_eval's test selection), one batch, fixed seed.
Metrics: CLIP R@1/R@5/score + shuffle control (test captions), thumb consistency, KID + FID (small-N, vs 4000 real test),
noise: speckle = mean |img - median3x3(img)|, |Laplacian| of luminance, both vs the SAME captions' real photos;
smoothness guard: local colour std and fraction of near-flat 4x4 patches (over-smoothing = flat blobs).
Usage: python evaluation/sampling_sweep.py CKPT --data DIR --out DIR [--n 96] [--only S0,S1]"""
from __future__ import annotations
import argparse, json, sys, time
from pathlib import Path
import numpy as np
import torch
ROOT = Path(__file__).resolve().parents[1]
for p in ("model", "data", "evaluation"):
    sys.path.insert(0, str(ROOT / p))
from t2i_core import layout_of, make_model_l  # noqa: E402
from t2i_sampling import generate_ext  # noqa: E402
import coco_eval as CE  # noqa: E402
from coco64 import center64  # noqa: E402

DEMO = ["a red bus on a city street", "a yellow bus on a city street", "a blue bus on a city street", "a green bus on a city street",
        "a giraffe eating leaves from a tree", "a giraffe standing in a grassy field", "an elephant standing in a grassy field",
        "a zebra standing in a grassy field", "a pizza on a plate", "a plate of food with broccoli", "a surfer riding a wave",
        "a train on the tracks", "a skier on a snowy hill", "kites flying in the blue sky", "a boat on the ocean at sunset",
        "a red stop sign"]


def S(t=1.0, k=0, p=1.0, tt=None, tk=None, tp=None):
    return {"img": {"t": t, "k": k, "p": p}, "thumb": {"t": t if tt is None else tt, "k": k if tk is None else tk, "p": p if tp is None else tp}}


SETTINGS = {   # name -> (cfg, options, label)
    "S0": (3.0, S(), "baseline cfg3 t1.0"),
    "S1": (3.0, S(t=0.9), "cfg3 t0.9"),
    "S2": (3.0, S(t=0.8), "cfg3 t0.8"),
    "S3": (3.0, S(t=0.7), "cfg3 t0.7"),
    "S4": (3.0, S(k=64), "cfg3 top-k 64"),
    "S5": (3.0, S(k=32), "cfg3 top-k 32"),
    "S6": (3.0, S(p=0.9), "cfg3 top-p 0.9"),
    "S7": (4.0, S(t=0.8), "cfg4 t0.8"),
    "S8": (4.0, S(p=0.9), "cfg4 top-p 0.9"),
    "S9": (3.0, S(t=1.0, tt=0.7), "cfg3 thumb t0.7 / img t1.0"),
    "S10": (3.0, S(t=0.7, tt=1.0), "cfg3 thumb t1.0 / img t0.7"),
}


class Data:
    def __init__(self, root):
        root = Path(root)
        self.val72 = np.load(root / "val72.npy", mmap_mode="r")
        self.cap_val = json.loads((root / "captions.json").read_text())["val"]
        sp = np.load(root / "splits.npz"); self.test = sp["test"]

    def val64(self, idx):
        return np.ascontiguousarray(center64(np.asarray(self.val72[np.asarray(idx)]))).reshape(len(idx), 64, 64, 3)

    def cap(self, i):
        cs = self.cap_val[int(i)]; return cs[(int(i) * 7) % len(cs)]


def lum(x):
    x = np.asarray(x, np.float32); return 0.299 * x[..., 0] + 0.587 * x[..., 1] + 0.114 * x[..., 2]


def noise_stats(imgs):
    from scipy.ndimage import median_filter
    x = np.asarray(imgs, np.float32)
    med = median_filter(x, size=(1, 3, 3, 1), mode="nearest")
    speckle = np.abs(x - med).mean((1, 2, 3))
    L = lum(x)
    lap = np.abs(4 * L[:, 1:-1, 1:-1] - L[:, :-2, 1:-1] - L[:, 2:, 1:-1] - L[:, 1:-1, :-2] - L[:, 1:-1, 2:]).mean((1, 2))
    p = x.reshape(len(x), 16, 4, 16, 4, 3).std((2, 4)).mean(-1)          # 4x4 patch std, (n,16,16)
    flat = (p < 2.0).mean((1, 2))
    return {"speckle": float(speckle.mean()), "laplacian": float(lap.mean()), "patch_std": float(p.mean()), "flat_frac": float(flat.mean()),
            "img_std": float(x.std((1, 2)).mean())}


def kid(a, b, n_sub=50, sub=96, seed=0):
    rng = np.random.RandomState(seed); d = a.shape[1]; vals = []
    m = min(sub, len(a), len(b))
    for _ in range(n_sub):
        x = a[rng.choice(len(a), m, replace=False)]; y = b[rng.choice(len(b), m, replace=False)]
        kxx = (x @ x.T / d + 1) ** 3; kyy = (y @ y.T / d + 1) ** 3; kxy = (x @ y.T / d + 1) ** 3
        vals.append((kxx.sum() - np.trace(kxx)) / (m * (m - 1)) + (kyy.sum() - np.trace(kyy)) / (m * (m - 1)) - 2 * kxy.mean())
    return float(np.mean(vals)), float(np.std(vals))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("ckpt"); ap.add_argument("--data", required=True); ap.add_argument("--out", required=True)
    ap.add_argument("--n", type=int, default=96); ap.add_argument("--only", default=""); ap.add_argument("--seed", type=int, default=1234)
    ap.add_argument("--rows", type=int, default=256); ap.add_argument("--device", default="cuda")
    a = ap.parse_args()
    dev = torch.device(a.device); out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    ck = torch.load(a.ckpt, map_location="cpu", weights_only=False)
    s = ck["settings_t2i"]; lay = layout_of(s); T = int(s.get("thumb", 0) or 0)
    model = make_model_l(s["d_model"], s["n_layers"], s["n_heads"], s.get("pos", "learned"), lay)
    model.load_state_dict({k: v.float() if v.is_floating_point() else v for k, v in ck["model"].items()}); model.to(dev).eval()
    d = Data(a.data)
    sel = np.sort(np.random.RandomState(0).choice(d.test, min(1000, len(d.test)), replace=False))[:a.n]   # = final_eval selection
    tcaps = [d.cap(i) for i in sel]
    caps = DEMO + tcaps
    clip = CE.Clip(dev)
    real_path = out / "real.json"
    if not real_path.exists():
        real = d.val64(sel)
        fr = CE.inception_feats(d.val64(d.test), dev)
        np.save(out / "real_test_incep.npy", fr)
        rr = {"caption": CE.caption_scores(clip, real, tcaps), "noise": noise_stats(real), "kid_real_n_vs_test": kid(CE.inception_feats(real, dev), fr),
              "fid_real_n_vs_test": CE.fid_from_feats(CE.inception_feats(real, dev), fr), "n": len(sel)}
        real_path.write_text(json.dumps(rr, indent=1)); np.savez_compressed(out / "real.npz", images=real, captions=np.array(tcaps))
        print("REAL", json.dumps(rr), flush=True)
    fr = np.load(out / "real_test_incep.npy")
    names = [x for x in (a.only.split(",") if a.only else SETTINGS)]
    for name in names:
        if (out / f"{name}.json").exists():
            print("skip", name, flush=True); continue
        cfg, opt, label = SETTINGS[name]
        t0 = time.time()
        imgs, ths = generate_ext(model, caps, cfg, dev, a.seed, T, thumb=opt["thumb"], img=opt["img"], rows=a.rows)
        gen_t = time.time() - t0
        ti = imgs[len(DEMO):]
        fg = CE.inception_feats(ti, dev)
        res = {"name": name, "label": label, "cfg": cfg, "opt": opt, "n_test": len(ti), "seed": a.seed,
               "caption": CE.caption_scores(clip, ti, tcaps),
               "demo_caption": CE.caption_scores(clip, imgs[:len(DEMO)], DEMO),
               "noise": noise_stats(ti), "noise_demo": noise_stats(imgs[:len(DEMO)]),
               "kid": kid(fg, fr), "fid_small_n": CE.fid_from_feats(fg, fr),
               "thumb_consistency": CE.TE.thumb_consistency(imgs, ths), "gen_seconds": round(gen_t, 1)}
        np.savez_compressed(out / f"{name}.npz", images=imgs, thumbs=ths, captions=np.array(caps))
        (out / f"{name}.json").write_text(json.dumps(res, indent=1))
        print("DONE", name, json.dumps({k: res[k] for k in ("label", "kid", "fid_small_n", "gen_seconds")}),
              "r1", res["caption"]["r1"], "noise", json.dumps(res["noise"]), flush=True)
    print("SWEEP_DONE", flush=True)


if __name__ == "__main__":
    main()
