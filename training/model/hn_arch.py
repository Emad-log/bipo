#!/usr/bin/env python3
"""--arch hnet-fixed / hnet-learned for the hb trainer stack (2026-10-29). Import AFTER train_mb_cub (which pops --arch / --mb-*).
install(W, arch, hn, alpha) patches, the same way train_mb_cub patches its own archs:
  train_t2i_coco.make_model_l -> HNetChunkHybrid(layout.seq, mode=..., **hn)  (model.arch = arch)
  t2i_sampling.sample_ext     -> hn_sample.sample_hn for hnet models (CFG null rows, pick() as train_mb_cub.sample_any)
  train_t2i_coco.joint_loss_l -> + alpha * model.last_ratio_loss (set by the TRAINING forward; consumed once, so a stale value is
                                 never reused); prints a CHUNKS line every 50 micro-batches (max / mean chunks per image, B/chunk)
  mb_final.load               -> builds hnet models from ckpt settings_t2i (arch, mb = hn dict)
Kill rule (scope doc, C only): rolling mean bytes/chunk over the last 2 CHUNKS windows outside [6, 24] after 1,000 steps, or any
micro-batch with > 2,048 chunks in one image -> OUT/KC.json + trainer.stop_reason (no best.json -> the pipeline sees KC.json)."""
from __future__ import annotations
import json, sys, time
from pathlib import Path
import torch
import hnet_chunk as HC
import hn_sample as HS

HN_DEFAULT = dict(d_global=960, n_global=7, h_global=15, d_out=384, n_enc=2, n_dec=2, h_out=6, win=64, patch=12, ratio=12.0,
                  per_sample=True, min_gap=8, max_gap=48)
TRAINER = None
_ST = {"calls": 0, "max": 0, "sum": 0.0, "n": 0, "win": [], "killed": False}
L_IMG = 12610 - 1 - HC.T0


def build(seq, arch, hn):
    m = HC.HNetChunkHybrid(seq, mode="fixed" if arch == "hnet-fixed" else "learned", **hn)
    m.arch = arch
    return m


def _kill(why):
    _ST["killed"] = True
    t = TRAINER
    if t is not None and not t.stop_reason:
        t.stop_reason = "KC " + why
        (t.out / "KC.json").write_text(json.dumps({"reason": why, "step": t.step, "time": time.strftime("%FT%T%z")}) + "\n")
    print("KC_TRIP " + why, flush=True)


def install(W, arch, hn, alpha):
    B, TS = W.B, W.TS
    prev_make, prev_sample, prev_loss = B.make_model_l, TS.sample_ext, B.joint_loss_l

    def make(d_model, n_layers, n_heads, pos="learned", layout=None):
        return build(layout.seq, arch, hn) if arch.startswith("hnet") else prev_make(d_model, n_layers, n_heads, pos, layout)

    def loss(logits, x, wts, layout):
        out = prev_loss(logits, x, wts, layout)
        t = TRAINER; m = getattr(t, "model", None)
        if m is None or not m.training or getattr(m, "last_ratio_loss", None) is None:
            return out
        rl = m.last_ratio_loss; nc = m.last_nchunk; m.last_ratio_loss = None
        _ST["calls"] += 1; _ST["max"] = max(_ST["max"], int(nc.max())); _ST["sum"] += float(nc.float().mean()); _ST["n"] += 1
        if int(nc.max()) > 2048:
            _kill(f"micro-batch with {int(nc.max())} chunks in one image (> 2,048)")
        if _ST["calls"] % 50 == 0:
            mean = _ST["sum"] / _ST["n"]; bpc = L_IMG / mean
            print(f"CHUNKS step {t.step} max_per_img {_ST['max']} mean_per_img {mean:.1f} bytes_per_chunk {bpc:.2f} ratio_loss {float(rl):.4f}", flush=True)
            _ST["win"] = (_ST["win"] + [bpc])[-2:]; _ST["max"] = 0; _ST["sum"] = 0.0; _ST["n"] = 0
            if arch == "hnet-learned" and t.step >= 1000 and len(_ST["win"]) == 2 and all(not (6 <= b <= 24) for b in _ST["win"]):
                _kill(f"mean bytes/chunk {_ST['win']} outside [6, 24] for 2 windows")
        if alpha:
            l0, ic, cc = out
            return l0 + alpha * rl.to(l0.dtype), ic, cc
        return out

    B.make_model_l = make; B.joint_loss_l = loss
    install_sampling(TS)
    install_load()


def install_sampling(TS):
    """t2i_sampling.sample_ext -> sample_hn for hnet models; everything else goes to the previous sampler (train_mb_cub.sample_any
    once train_mb_cub / mb_final has been imported). Idempotent."""
    prev_sample = TS.sample_ext
    if getattr(prev_sample, "_hn", False):
        return

    def sample(model, prefixes, layout, cfg_w=1.0, thumb=TS.PLAIN, img=TS.PLAIN, generator=None, n=None):
        import t2i_core
        n = t2i_core.IMG_BYTES if n is None else n
        if not str(getattr(model, "arch", "")).startswith("hnet"):
            return prev_sample(model, prefixes, layout, cfg_w, thumb, img, generator, n)
        model.eval(); dev = prefixes.device; Bn = prefixes.shape[0]
        rows = torch.cat([prefixes, t2i_core.encode_captions([""], dev)[0][0].view(1, -1).expand(Bn, -1)]) if cfg_w != 1.0 else prefixes
        pick = lambda lg, kind: torch.multinomial(TS.probs(lg, **{k: (thumb if kind == "thumb" else img)[k] for k in ("t", "k", "p")}), 1, generator=generator)  # noqa: E731
        return HS.sample_hn(model, rows, layout, Bn, cfg_w, pick, n)
    sample._hn = True
    TS.sample_ext = sample


def install_load():
    _a = sys.argv; sys.argv = ["x"]
    import mb_final as MF
    sys.argv = _a
    prev = MF.load

    def load(path, dev):
        ck = torch.load(path, map_location="cpu", weights_only=False); s = ck["settings_t2i"]
        if not str(s.get("arch", "")).startswith("hnet"):
            return prev(path, dev)
        from t2i_core import layout_of
        m = build(layout_of(s).seq, s["arch"], s["mb"])
        m.load_state_dict({k: v.float() if v.is_floating_point() else v for k, v in ck["model"].items()})
        return m.to(dev).eval(), int(ck.get("step", -1))
    if not getattr(prev, "_hn", False):
        load._hn = True; MF.load = load
