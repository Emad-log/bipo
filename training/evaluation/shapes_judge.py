#!/usr/bin/env python3
"""Attribute judge for 3dshapes samples: a small CNN with one head per factor
(floor/wall/object colour, scale, shape, orientation). EVALUATION ONLY - it never touches the generator.

Trained on real 3dshapes images from ALL tiers (it is a scorer, not the generator), tested on disjoint real images;
the test report includes accuracy on real held-out-combination images (= the ceiling for generated samples).
Input: uint8 (N, 64, 64, 3) -> 2x2 average-pooled to 32x32 inside the net.
  python evaluation/shapes_judge.py train --data DIR --out evaluation/vendor/shapes_judge.pt [--n 120000 --epochs 3]
"""
from __future__ import annotations
import argparse, json, sys, time
from pathlib import Path
import numpy as np
import torch, torch.nn as nn, torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "data"))
from shapes3d import SIZES, FACTORS, SIZE_BIN, ShapesData  # noqa: E402

DEFAULT_WEIGHTS = ROOT / "evaluation/vendor/shapes_judge.pt"


class Judge(nn.Module):
    def __init__(self, w=48):
        super().__init__()
        def blk(i, o):
            return nn.Sequential(nn.Conv2d(i, o, 3, padding=1), nn.BatchNorm2d(o), nn.ReLU(), nn.Conv2d(o, o, 3, padding=1),
                                 nn.BatchNorm2d(o), nn.ReLU(), nn.MaxPool2d(2))
        self.body = nn.Sequential(blk(3, w), blk(w, 2 * w), blk(2 * w, 4 * w))          # 32 -> 4
        self.fc = nn.Sequential(nn.Flatten(), nn.Linear(4 * w * 16, 256), nn.ReLU())
        self.heads = nn.ModuleList([nn.Linear(256, k) for k in SIZES])

    def forward(self, x_u8):                     # (N, 64, 64, 3) uint8
        x = x_u8.permute(0, 3, 1, 2).float() / 127.5 - 1
        x = F.avg_pool2d(x, 2)
        h = self.fc(self.body(x))
        return [hd(h) for hd in self.heads]


def load_judge(path=DEFAULT_WEIGHTS, device="cpu"):
    ck = torch.load(path, map_location="cpu", weights_only=True)
    m = Judge(ck.get("width", 48)); m.load_state_dict(ck["model"]); return m.to(device).eval()


@torch.no_grad()
def predict(judge, imgs: np.ndarray, bs=512):
    """imgs uint8 (N,64,64,3) -> int64 (N,6) predicted factor indices."""
    dev = next(judge.parameters()).device
    out = []
    for b in range(0, len(imgs), bs):
        x = torch.from_numpy(np.ascontiguousarray(imgs[b:b + bs])).to(dev)
        out.append(torch.stack([h.argmax(1) for h in judge(x)], 1).cpu())
    return torch.cat(out).numpy() if out else np.zeros((0, 6), np.int64)


def score(pred: np.ndarray, target: np.ndarray):
    """Per-factor accuracy; scale scored at the caption's word granularity (4 bins); 'all4' = floor+wall+object+shape."""
    sb = np.array(SIZE_BIN)
    acc = {name: float((pred[:, j] == target[:, j]).mean()) for j, name in enumerate(FACTORS) if name not in ("scale",)}
    acc["scale_word"] = float((sb[pred[:, 3]] == sb[target[:, 3]]).mean())
    acc["all4"] = float(((pred[:, [0, 1, 2, 4]] == target[:, [0, 1, 2, 4]]).all(1)).mean())
    acc["n"] = int(len(pred))
    return acc


def train(a):
    torch.manual_seed(0); rng = np.random.RandomState(0)
    d = ShapesData(Path(a.data))
    N = len(d.factors)
    perm = rng.permutation(N)
    tr, te = np.sort(perm[:a.n]), np.sort(perm[a.n:a.n + a.n_test])
    t0 = time.time()
    Xtr = np.asarray(d.images[tr]).reshape(-1, 64, 64, 3); Ytr = d.factors[tr]
    Xte = np.asarray(d.images[te]).reshape(-1, 64, 64, 3); Yte = d.factors[te]
    print(f"loaded {len(tr)} train / {len(te)} test in {time.time() - t0:.0f}s", flush=True)
    m = Judge(a.width)
    opt = torch.optim.AdamW(m.parameters(), lr=2e-3, weight_decay=1e-4)
    steps = a.epochs * (len(tr) // a.bs); sched = torch.optim.lr_scheduler.OneCycleLR(opt, 2e-3, total_steps=steps)
    Xt, Yt = torch.from_numpy(Xtr), torch.from_numpy(Ytr)
    s = 0
    for ep in range(a.epochs):
        m.train(); p = torch.randperm(len(tr))
        for b in range(0, len(tr) - a.bs + 1, a.bs):
            i = p[b:b + a.bs]
            outs = m(Xt[i]); loss = sum(F.cross_entropy(o, Yt[i, j]) for j, o in enumerate(outs))
            opt.zero_grad(); loss.backward(); opt.step(); sched.step(); s += 1
            if s % 100 == 0:
                print(f"ep {ep} step {s}/{steps} loss {loss.item():.3f} {time.time() - t0:.0f}s", flush=True)
    m.eval()
    pred = predict(m, Xte)
    tiers = {}
    gidx = te
    for k in ("train", "val", "heldout_pair", "heldout_triple"):
        sel = np.isin(gidx, d.splits[k])
        if sel.any():
            tiers[k] = score(pred[sel], Yte[sel])
    rep = {"overall": score(pred, Yte), "by_tier": tiers, "n_train": len(tr), "epochs": a.epochs, "seconds": round(time.time() - t0)}
    out = Path(a.out); out.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"model": m.state_dict(), "width": a.width, "report": rep}, out)
    out.with_suffix(".json").write_text(json.dumps(rep, indent=1) + "\n")
    print(json.dumps(rep, indent=1))


def main():
    ap = argparse.ArgumentParser(); sub = ap.add_subparsers(dest="cmd", required=True)
    t = sub.add_parser("train"); t.add_argument("--data", required=True); t.add_argument("--out", default=str(DEFAULT_WEIGHTS))
    t.add_argument("--n", type=int, default=120000); t.add_argument("--n-test", type=int, default=20000)
    t.add_argument("--epochs", type=int, default=3); t.add_argument("--bs", type=int, default=128); t.add_argument("--width", type=int, default=48)
    a = ap.parse_args()
    train(a)


if __name__ == "__main__":
    main()
