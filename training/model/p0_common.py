"""Phase 0 harness common (2026-10-16). Import AFTER setting BYTE_RES."""
from __future__ import annotations
import os, sys, json
from pathlib import Path
import numpy as np
HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent / "evaluation"), str(HERE.parent / "data")]


def load_model(path, dev, cached=False):
    """mb_final.load (hb / hybrid128 / flat). cached=True + hybrid128 -> Hybrid128PG(k=3, n_low=0) (exact K=1 net) and
    hybrid128.sample_h128 is swapped for the KV-cached pixgroup.sample_h128pg."""
    import torch
    _a = sys.argv; sys.argv = ["x"]
    import mb_final as MF
    sys.argv = _a
    if not cached:
        return MF.load(path, dev)
    import hybrid128 as H128, pixgroup as PG
    from t2i_core import layout_of
    ck = torch.load(path, map_location="cpu", weights_only=False); s = ck["settings_t2i"]
    assert s.get("arch") == "hybrid128", s.get("arch")
    m = PG.Hybrid128PG(layout_of(s).seq, k=3, n_low=0, **s["mb"])
    m.load_state_dict({k: v.float() if v.is_floating_point() else v for k, v in ck["model"].items()}, strict=True)
    H128.sample_h128 = PG.sample_h128pg
    m.arch = "hybrid128"                      # so train_mb_cub.sample_any routes to (the swapped) hybrid128 sampler
    return m.to(dev).eval(), int(ck.get("step", -1))


def streak(imgs, period=8):
    """imgs (n,S,S,3) uint8 native res. aniso = E|dy| / E|dx| (horizontal smear -> >1; real photos ~1).
    seam = E|dx| at x % period == 0 (patch-24 = 8-pixel boundaries) / E|dx| elsewhere (patch-specific streaks -> >1)."""
    a = np.asarray(imgs, np.float32)
    dx = np.abs(a[:, :, 1:] - a[:, :, :-1]).mean((0, 1, 3)); dy = np.abs(a[:, 1:] - a[:, :-1]).mean()
    xb = np.arange(1, a.shape[2]); seam = xb % period == 0
    return {"aniso_dy_over_dx": float(dy / dx.mean()), "seam_ratio": float(dx[seam].mean() / dx[~seam].mean()),
            "mean_abs_dx": float(dx.mean()), "mean_abs_dy": float(dy)}


def block_mean(imgs, T):
    a = np.asarray(imgs, np.float32); n, S = a.shape[0], a.shape[1]; f = S // T
    return a.reshape(n, T, f, T, f, 3).mean((2, 4))


def stage_consistency(child, parent):
    """MAE (0-255) between the child stage block-averaged down to the parent's size and the parent it was conditioned on."""
    p = np.asarray(parent, np.float32); return float(np.abs(block_mean(child, p.shape[1]) - p).mean())


def upsample(imgs, S, mode="bilinear"):
    from PIL import Image
    r = Image.Resampling.BILINEAR if mode == "bilinear" else Image.Resampling.NEAREST
    return np.stack([np.asarray(Image.fromarray(np.asarray(x, np.uint8)).resize((S, S), r)) for x in imgs])
