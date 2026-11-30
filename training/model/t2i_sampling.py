#!/usr/bin/env python3
"""Sampling options for the thumbnail-first byte t2i model (2026-10-10 sampling sweep). t2i_core is NOT edited.
sample_ext = t2i_core.sample_images_l (thumbnail layout) + per-part temperature / top-k / top-p (nucleus) on the sampled
thumbnail and image bytes. Caption handling, separator, CFG (null caption row) are exactly as in t2i_core.
With thumb=img=dict(t=1.0, k=0, p=1.0) the draws are bit-identical to sample_images_l (same generator, same multinomial)."""
from __future__ import annotations
import torch
import torch.nn.functional as F
from t2i_core import encode_captions, _embed, _block, _block_chunk, SEP, IMG_BYTES, Layout, from_stream
import numpy as np
import os as _os
RES = int(_os.environ.get("BYTE_RES", "64"))   # 2026-10-14 image side (see t2i_core.RES)

PLAIN = {"t": 1.0, "k": 0, "p": 1.0}


def probs(lg, t=1.0, k=0, p=1.0):
    """logits (B,256) -> probabilities after temperature, top-k, top-p. Identity path when (1, 0, 1)."""
    lg = lg / t
    if k and k < lg.shape[-1]:
        kth = lg.topk(k, -1).values[:, -1:]
        lg = lg.masked_fill(lg < kth, float("-inf"))
    if p < 1.0:
        s, idx = lg.sort(-1, descending=True)
        ps = F.softmax(s, -1)
        drop = (ps.cumsum(-1) - ps) >= p                    # keep the smallest prefix whose mass reaches p (top-1 always kept)
        lg = lg.scatter(-1, idx, s.masked_fill(drop, float("-inf")))
    return F.softmax(lg, -1)


@torch.no_grad()
def sample_ext(model, prefixes, layout: Layout, cfg_w=1.0, thumb=PLAIN, img=PLAIN, generator=None, n=IMG_BYTES):
    assert layout.thumb and not layout.k, "thumbnail-first layout only"
    model.eval()
    dev = prefixes.device
    B = prefixes.shape[0]
    guided = cfg_w != 1.0
    rows = torch.cat([prefixes, encode_captions([""], dev)[0][0].view(1, -1).expand(B, -1)]) if guided else prefixes
    cache = [None] * len(model.blocks)
    cos, sin = getattr(model, "rope_cos", None), getattr(model, "rope_sin", None)
    total = layout.seq

    def run(idx, pos0):
        x = _embed(model, idx, pos0)
        for i, blk in enumerate(model.blocks):
            if pos0 == 0 or idx.shape[1] == 1:
                x = _block(blk, x, pos0, cache, i, total, cos, sin)
            else:
                x = _block_chunk(blk, x, pos0, cache, i, total, cos, sin)
        return model.lm_head(model.norm_f(x[:, -1:]))[:, 0].float()

    lg = run(rows, 0)
    out = torch.empty(B, n, dtype=torch.long, device=dev)
    th = torch.empty(B, layout.thumb_bytes, dtype=torch.long, device=dev)
    t = 0
    for kind, s, e in layout.segments[1:]:
        if t >= n:
            break
        if kind == "sep":
            lg = run(torch.full((rows.shape[0], 1), SEP, dtype=torch.long, device=dev), s)
            continue
        opt = thumb if kind == "thumb" else img
        for p in range(s, e):
            if guided:
                lg = lg[B:] + cfg_w * (lg[:B] - lg[B:])
            nxt = torch.multinomial(probs(lg, opt["t"], opt["k"], opt["p"]), 1, generator=generator)
            if kind == "thumb":
                th[:, p - s] = nxt[:, 0]
            else:
                out[:, t] = nxt[:, 0]; t += 1
                if t >= n or p == total - 1:
                    break
            if p + 1 < e:
                lg = run(torch.cat([nxt, nxt]) if guided else nxt, p)
            else:
                run(torch.cat([nxt, nxt]) if guided else nxt, p)
    return out, th


def generate_ext(model, caps, cfg_w, dev, seed, thumb_T=8, thumb=PLAIN, img=PLAIN, rows=256):
    """captions -> (uint8 (N,64,64,3) natural orientation, thumbs (N,T,T,3)). Same batching / autocast as t2i_eval.generate."""
    lay = Layout(0, thumb_T)
    per = max(1, rows // (2 if cfg_w != 1.0 else 1))
    g = torch.Generator(device=dev).manual_seed(seed)
    out, ths = [], []
    for b in range(0, len(caps), per):
        pre, _ = encode_captions(caps[b:b + per], dev)
        with torch.autocast("cuda", dtype=torch.bfloat16) if dev.type == "cuda" else torch.autocast("cpu", enabled=False):
            x, th = sample_ext(model, pre, lay, cfg_w=cfg_w, thumb=thumb, img=img, generator=g)
        out.append(from_stream(x.clamp(0, 255).to("cpu", torch.uint8).numpy(), "raster").reshape(-1, RES, RES, 3))
        ths.append(th.clamp(0, 255).to("cpu", torch.uint8).numpy().reshape(len(pre), thumb_T, thumb_T, 3))
    return np.concatenate(out), np.concatenate(ths)
