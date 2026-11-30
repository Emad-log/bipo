#!/usr/bin/env python3
"""CLIP retrieval R@1 / R@5 for samples at two cfg values, paired prompt bootstrap (2026-11-04; generalizes
cocob-score/stats.py and weightedit/holdout-cfg/stats.py, which have hard-coded paths and are kept under scoring/ for reference).
Files: DIR/samples-PREFIX-cfgC-sS.npz (images (n,64,64,3) uint8, captions), written by model/hn_p0_sample.py --label PREFIX-cfgC-sS.
Retrieval: open_clip ViT-B-32-quickgelu (OpenAI), image 64->224 bicubic. Per image: rank of its own caption among itself + k-1 random
other captions from the same set (k=32, rng seed 0 -> chance R@1 = 1/32). Same distractors for every cfg/seed, so the diff is paired.
Pooled over seeds: diff = cfg_b - cfg_a, 95% CI from 10,000 bootstrap resamples of PROMPTS (each resample keeps all seeds of a prompt).
  python evaluation/cfg_compare.py --dir RUN/samples --prefix final --cfgs 3 6 --seeds 1234 5678 --out RUN/eval/cfg-compare.json
Optional --real DATA/coco: also scores the real test images (ceiling; COCO B holdout real R@1 was 0.18 at n=128)."""
import argparse, json, sys
from pathlib import Path
import numpy as np
import torch
sys.path.insert(0, str(Path(__file__).resolve().parent))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", required=True); ap.add_argument("--prefix", default="final")
    ap.add_argument("--cfgs", nargs=2, type=float, default=[3, 6]); ap.add_argument("--seeds", nargs="+", type=int, default=[1234])
    ap.add_argument("--k", type=int, default=32); ap.add_argument("--boot", type=int, default=10000)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu"); ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--real"); ap.add_argument("--out")
    ap.add_argument("--evalset", help="evalset-final-cfgC.json: its items' idx give the exact val rows for the real-photo ceiling (2026-11-19, review #24)")
    a = ap.parse_args(); torch.set_num_threads(a.threads)
    from coco_eval import Clip
    fmt = lambda c: f"{c:g}"
    A = {(c, s): np.load(Path(a.dir) / f"samples-{a.prefix}-cfg{fmt(c)}-s{s}.npz", allow_pickle=True) for c in a.cfgs for s in a.seeds}
    caps = [str(x) for x in A[(a.cfgs[0], a.seeds[0])]["captions"]]
    for k, v in A.items():
        assert [str(x) for x in v["captions"]] == caps, f"caption mismatch {k}"
    n = len(caps); k = min(a.k, n)
    clip = Clip(a.device); te = clip.texts(caps)
    rng = np.random.RandomState(0)
    D = [rng.choice(np.array([j for j in range(n) if j != i]), k - 1, replace=False) for i in range(n)]

    def ranks(imgs):
        sims = (clip.images(imgs) @ te.T).numpy()
        return np.array([int((sims[i, D[i]] > sims[i, i]).sum()) + 1 for i in range(n)])
    R = {key: ranks(v["images"]) for key, v in A.items()}
    res = {"n": n, "k": k, "chance_r1": 1 / k, "seeds": a.seeds, "cfgs": a.cfgs, "per": {}, "pooled": {}}
    out = []
    for key, r in R.items():
        res["per"][f"cfg{fmt(key[0])}-s{key[1]}"] = {"R@1": float((r == 1).mean()), "R@5": float((r <= 5).mean()), "mean_rank": float(r.mean())}
    br = np.random.default_rng(0)
    for nm, f in (("R@1", lambda r: r == 1), ("R@5", lambda r: r <= 5)):
        xa = np.stack([f(R[(a.cfgs[0], s)]) for s in a.seeds]).astype(float)   # (seeds, n)
        xb = np.stack([f(R[(a.cfgs[1], s)]) for s in a.seeds]).astype(float)
        dp = (xb - xa).mean(0)
        bs = [dp[br.integers(0, n, n)].mean() for _ in range(a.boot)]; lo, hi = np.percentile(bs, [2.5, 97.5])
        res["pooled"][nm] = {f"cfg{fmt(a.cfgs[0])}": xa.mean(), f"cfg{fmt(a.cfgs[1])}": xb.mean(), "diff": dp.mean(), "ci95": [lo, hi]}
        out.append(f"CLIP {nm} n={n} x {len(a.seeds)} seeds: cfg{fmt(a.cfgs[0])} {xa.mean():.4f} cfg{fmt(a.cfgs[1])} {xb.mean():.4f} "
                   f"diff {dp.mean():+.4f} 95% CI {lo:+.4f}..{hi:+.4f} (chance R@1 {1 / k:.4f})")
    if a.real:
        cj = json.load(open(Path(a.real) / "captions.json")); v72 = np.load(Path(a.real) / "val72.npy", mmap_mode="r")
        ev = A[(a.cfgs[0], a.seeds[0])]
        idx = [int(i) for i in ev["idx"]] if "idx" in ev.files else None
        if idx is None and a.evalset:
            items = json.load(open(a.evalset))["ab64"][:n]
            assert [it["caption"] for it in items] == caps, "evalset captions differ from the samples' captions"
            idx = [int(it["idx"]) for it in items]
        if idx is None:   # map captions back to val rows (caption 0 of each row, as the evalset builder does)
            m = {c[0]: i for i, c in enumerate(cj["val"])}; idx = [m[c] for c in caps]
        rr = ranks(np.asarray(v72[idx])[:, 4:68, 4:68]); res["real"] = {"R@1": float((rr == 1).mean()), "R@5": float((rr <= 5).mean())}
        out.append(f"CLIP real images R@1 {(rr == 1).mean():.4f} R@5 {(rr <= 5).mean():.4f}")
    for key in R:
        out.append(f"cfg{fmt(key[0])} seed {key[1]}: R@1 {res['per'][f'cfg{fmt(key[0])}-s{key[1]}']['R@1']:.4f} mean rank {R[key].mean():.2f} of {k}")
    print("\n".join(out))
    if a.out:
        Path(a.out).parent.mkdir(parents=True, exist_ok=True)
        json.dump(res, open(a.out, "w"), indent=1, default=float)


if __name__ == "__main__":
    main()
