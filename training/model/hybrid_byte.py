#!/usr/bin/env python3
"""Hybrid byte model (2026-10-13). PURE BYTES, same one 12,610-byte stream as flat / MegaByte
(caption 128 B + SEP + 8x8 thumb 192 B + SEP + 64x64 RGB). Nothing tokenised; the split is by POSITION only:
  front  : bytes 0..323 (caption, SEP, thumbnail, SEP, first 2 image bytes) -> ONE global position PER BYTE (flat, like GPTByte).
           front token j = f_emb(byte j) + pos j, predicts byte j+1 with f_head (bytes 1..323).
  image  : bytes 324..12609 -> the SAME fixed 12-byte patches as mbcc (patches k = 27..1050, positions identical to MegaByte's, so the
           mbcc patch embedding, local decoder and patch position rows load unchanged). Global input of patch k = concat byte embeddings
           of patch k-1 (patch 26 = front bytes 312..323); local decoder predicts patch k's 12 bytes from g2l(global_k).
  One causal global transformer over 324 + 1024 = 1,348 positions (vs 12,609 flat, 1,051 MegaByte). Exact AR likelihood.
Interface = GPTByte: model(idx (B,T)) -> (logits (B,T,256) for bytes 1..T, None, None). T <= 323 runs the flat front only."""
from __future__ import annotations
import math
import torch
import torch.nn as nn
import torch.nn.functional as F
from gpt_byte import Config, Block, RMSNorm
from megabyte import MegaByte, _gblock

NFP = 27                     # front = first 27*12 = 324 bytes (covers the 321-byte caption+SEP+thumbnail prefix)
NF = NFP * 12


class HybridByte(MegaByte):
    def __init__(self, seq, d_global=960, n_global=7, h_global=15, d_local=384, n_local=4, h_local=6, patch=12):
        super().__init__(seq, d_global, n_global, h_global, d_local, n_local, h_local, patch)
        assert patch == 12
        self.NG = NF + (self.K - NFP)                              # global positions: 324 bytes + 1024 patches
        self.g_pos = nn.Embedding(self.NG, d_global)
        self.f_emb = nn.Embedding(256, d_global)
        self.f_head = nn.Linear(d_global, 256, bias=False)
        for m in (self.g_pos, self.f_emb, self.f_head):
            nn.init.normal_(m.weight, 0.0, 0.02)
        self.arch = "hybrid"

    def ginputs(self, u, n_front, k_hi):
        """Global inputs: front tokens 0..n_front-1, then (if k_hi > NFP) patch tokens NFP..k_hi-1. u (R, >= 12*k_hi) bytes."""
        R = u.shape[0]
        xf = self.f_emb(u[:, :n_front]) + self.g_pos.weight[:n_front][None]
        if k_hi <= NFP:
            return xf
        e = self.g_emb(u[:, (NFP - 1) * self.P:(k_hi - 1) * self.P]).view(R, k_hi - NFP, self.P * self.e_g)
        xp = e + self.g_pos.weight[NF:NF + k_hi - NFP][None].to(e.dtype)
        return torch.cat([xf.to(xp.dtype), xp], 1)

    def forward(self, idx, targets=None, **kw):
        B, T = idx.shape
        if T <= NF - 1:                                           # flat front only (caption -> thumbnail training / gain probe)
            g = self.f_emb(idx) + self.g_pos.weight[:T][None]
            for b in self.g_blocks:
                g, _ = b(g, None, None)
            return self.f_head(self.g_norm(g)), None, None
        K = math.ceil((T + 1) / self.P); Lp = K * self.P
        u = F.pad(idx, (0, Lp - T))
        g = self.ginputs(u, NF, K)
        for b in self.g_blocks:
            g, _ = b(g, None, None)
        g = self.g_norm(g)
        lf = self.f_head(g[:, :NF - 1])                              # bytes 1..323
        n = K - NFP
        h = self.g2l(g[:, NF:]).reshape(B * n, self.P, -1)
        up = u[:, NF:].reshape(B * n, self.P)
        prev = u.view(B, K, self.P)[:, NFP - 1:K - 1, -1].reshape(-1)
        lp = self.run_local(self.local_in(up, prev) + h).view(B, n * self.P, 256)   # bytes 324..12K-1
        return torch.cat([lf.to(lp.dtype), lp], 1)[:, :T], None, None


@torch.no_grad()
def sample_hb(model, rows, layout, B, cfg_w, pick, n_img):
    """AR sampler with a global KV cache. rows (R, PREFIX) forced caption+SEP (R = 2B with CFG null rows). Returns (img (B,n_img), thumb)."""
    from t2i_core import SEP
    dev = rows.device; R = rows.shape[0]; P = model.P; seq = layout.seq
    Lp = math.ceil(seq / P) * P
    u = torch.zeros(R, Lp, dtype=torch.long, device=dev); u[:, :rows.shape[1]] = rows
    guided = R != B
    caches = [None] * len(model.g_blocks)
    (_, ts, te) = [s for s in layout.segments if s[0] == "thumb"][0]
    sep = layout.sep_pos; img0 = [s for s in layout.segments if s[0] == "img"][0][1]
    out = torch.empty(B, n_img, dtype=torch.long, device=dev); th = torch.empty(B, te - ts, dtype=torch.long, device=dev)

    def feed(x):
        for i, b in enumerate(model.g_blocks):
            x, caches[i] = _gblock(b, x, caches, i)
        return model.g_norm(x)

    def put(p, nxt):
        u[:, p] = torch.cat([nxt, nxt])[:, 0] if guided else nxt[:, 0]

    def mix(lg):
        lg = lg.float()
        return lg[B:] + cfg_w * (lg[:B] - lg[B:]) if guided else lg

    t = 0
    p = rows.shape[1]
    h = feed(model.f_emb(u[:, :p]) + model.g_pos.weight[:p][None])[:, -1]
    while p < NF:                                                  # flat front: bytes p = PREFIX..323
        if p == sep:
            u[:, p] = SEP
        else:
            kind = "thumb" if ts <= p < te else "img"
            nxt = pick(mix(model.f_head(h)), kind); put(p, nxt)
            if kind == "thumb":
                th[:, p - ts] = nxt[:, 0]
            else:
                out[:, t] = nxt[:, 0]; t += 1
        h = feed(model.f_emb(u[:, p:p + 1]) + model.g_pos.weight[p:p + 1][None])[:, -1]
        p += 1
    for k in range(NFP, Lp // P):
        if t >= n_img:
            break
        e = model.g_emb(u[:, (k - 1) * P:k * P]).reshape(R, 1, -1) + model.g_pos.weight[NF + k - NFP][None, None]
        hk = model.g2l(feed(e)).view(R, P, -1)
        for i in range(P):
            q = k * P + i
            if q >= seq or t >= n_img:
                break
            x = model.local_in(u[:, k * P:q + 1], u[:, k * P - 1]) + hk[:, :i + 1]
            nxt = pick(mix(model.run_local(x)[:, -1]), "img"); put(q, nxt)
            out[:, t] = nxt[:, 0]; t += 1
    assert img0 == sep + 1
    return out, th
