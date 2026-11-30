#!/usr/bin/env python3
"""Design D for the P1 pilot (2026-11-24): HybridByte with BIG image patches = one 4x4-pixel
block (48 bytes) per global position and a TINY local byte decoder (default 384x2). PURE BYTES, the same 12,610-byte stream as
HybridByte (caption 128 B + SEP + 8x8 thumb 192 B + SEP + 64x64 RGB raster). Exact AR likelihood, only the FACTORISATION ORDER of
the image changes: image bytes are predicted in BLOCK order (16x16 grid of 4x4 blocks, row-major; inside a block its 16 pixels
row-major, RGB interleaved). Every image byte is still predicted from bytes strictly before it in that order, so the summed NLL is
an exact likelihood of the same image and bits/byte are comparable with the raster-order HybridByte.
  front  : bytes 0..321 (caption, SEP, thumbnail, SEP) -> one global position per byte (flat), exactly as HybridByte's front
           (HybridByte's front is 324 bytes because it also holds 2 image bytes; here the image starts on a block boundary).
  image  : 256 patches of 48 bytes. Global input of patch k = concat byte embeddings of patch k-1 (patch -1 = front bytes 274..321).
           Local decoder (causal, 48 positions) predicts patch k's bytes from g2l(global_k) + the shifted byte embeddings.
  global : one causal transformer over 322 + 256 = 578 positions (HybridByte b87: 1,348).
Interface = HybridByte: model(idx (B,T)) -> (logits (B,T,256) for idx's next RASTER-stream bytes, None, None).
T <= 321 runs the flat front only. For T = 12,609 (training) the image logits are permuted back to raster positions."""
from __future__ import annotations
import math
import torch
import torch.nn as nn
import torch.nn.functional as F
from megabyte import MegaByte, _gblock

NF = 322          # front bytes = caption 128 + SEP + thumbnail 192 + SEP
RES = 64; BS = 4; NB = RES // BS; IMG = RES * RES * 3


def block_perm():
    """perm[j] = raster image index of block-order image byte j (j = ((by*16+bx)*16 + py*4+px)*3 + c)."""
    by, bx, py, px, c = torch.meshgrid(torch.arange(NB), torch.arange(NB), torch.arange(BS), torch.arange(BS), torch.arange(3), indexing="ij")
    return (((by * BS + py) * RES + (bx * BS + px)) * 3 + c).reshape(-1)


class HybridBlock(MegaByte):
    def __init__(self, seq, d_global=960, n_global=7, h_global=15, d_local=384, n_local=2, h_local=6, patch=48):
        super().__init__(seq, d_global, n_global, h_global, d_local, n_local, h_local, patch)
        assert patch == BS * BS * 3 and seq == NF + IMG, (patch, seq)
        self.NP = IMG // patch                                     # 256 image patches
        self.NG = NF + self.NP                                     # 578 global positions
        self.g_pos = nn.Embedding(self.NG, d_global)
        self.f_emb = nn.Embedding(256, d_global)
        self.f_head = nn.Linear(d_global, 256, bias=False)
        for m in (self.g_pos, self.f_emb, self.f_head):
            nn.init.normal_(m.weight, 0.0, 0.02)
        del self.g_pad                                             # unused here (patch -1 = front bytes); no grad-less params under DDP
        p = block_perm()
        self.register_buffer("perm", p, persistent=False)          # block j -> raster r
        self.register_buffer("inv", torch.argsort(p), persistent=False)   # raster r -> block j
        self.arch = "hybblk"

    def to_block(self, idx_full):
        """(B, NF + 12288) raster stream -> same stream with the image part in block order."""
        return torch.cat([idx_full[:, :NF], idx_full[:, NF:][:, self.perm]], 1)

    def ginputs(self, u, k_hi):
        """Global inputs for front tokens 0..NF-1 and patches 0..k_hi-1. u (R, >= NF + 48*k_hi) BLOCK-order stream."""
        R = u.shape[0]; P = self.P
        xf = self.f_emb(u[:, :NF]) + self.g_pos.weight[:NF][None]
        if k_hi <= 0:
            return xf
        e = self.g_emb(u[:, NF - P:NF + (k_hi - 1) * P]).view(R, k_hi, P * self.e_g)
        xp = e + self.g_pos.weight[NF:NF + k_hi][None].to(e.dtype)
        return torch.cat([xf.to(xp.dtype), xp], 1)

    def forward(self, idx, targets=None, **kw):
        B, T = idx.shape
        if T <= NF - 1:                                            # flat front only (caption -> thumbnail probes)
            g = self.f_emb(idx) + self.g_pos.weight[:T][None]
            for b in self.g_blocks:
                g, _ = b(g, None, None)
            return self.f_head(self.g_norm(g)), None, None
        assert T == NF + IMG - 1, f"HybridBlock needs the full stream minus its last byte (T={T})"
        u = self.to_block(F.pad(idx, (0, 1)))                      # the pad byte is the LAST byte in both orders: never an input
        P, n = self.P, self.NP
        g = self.ginputs(u, n)
        for b in self.g_blocks:
            g, _ = b(g, None, None)
        g = self.g_norm(g)
        lf = self.f_head(g[:, :NF - 1])                             # predicts bytes 1..321
        h = self.g2l(g[:, NF:]).reshape(B * n, P, -1)
        up = u[:, NF:].reshape(B * n, P)
        prev = u[:, NF - 1:NF - 1 + n * P].view(B, n, P)[:, :, 0].reshape(-1)   # last byte before each patch
        lp = self.run_local(self.local_in(up, prev) + h).view(B, n * P, 256)    # block-order image logits
        lr = lp[:, self.inv]                                        # raster image byte r <- its block-order logits
        return torch.cat([lf.to(lr.dtype), lr], 1), None, None


@torch.no_grad()
def sample_blk(model, rows, layout, B, cfg_w, pick, n_img):
    """AR sampler (global KV cache; the 48-byte local is re-run on the patch prefix, as sample_hb does with 12). rows (R, PREFIX)
    forced caption+SEP (R = 2B with CFG null rows). Returns (img (B, n_img) RASTER order, thumb (B, 192))."""
    from t2i_core import SEP
    dev = rows.device; R = rows.shape[0]; P = model.P
    assert n_img == IMG and layout.seq == NF + IMG
    u = torch.zeros(R, NF + IMG, dtype=torch.long, device=dev); u[:, :rows.shape[1]] = rows    # BLOCK-order stream
    guided = R != B
    caches = [None] * len(model.g_blocks)
    (_, ts, te) = [s for s in layout.segments if s[0] == "thumb"][0]
    sep = layout.sep_pos
    assert sep == NF - 1 and [s for s in layout.segments if s[0] == "img"][0][1] == NF
    th = torch.empty(B, te - ts, dtype=torch.long, device=dev)

    def feed(x):
        for i, b in enumerate(model.g_blocks):
            x, caches[i] = _gblock(b, x, caches, i)
        return model.g_norm(x)

    def put(p, nxt):
        u[:, p] = torch.cat([nxt, nxt])[:, 0] if guided else nxt[:, 0]

    def mix(lg):
        lg = lg.float()
        return lg[B:] + cfg_w * (lg[:B] - lg[B:]) if guided else lg

    p = rows.shape[1]
    h = feed(model.f_emb(u[:, :p]) + model.g_pos.weight[:p][None])[:, -1]
    while p < NF:                                                  # thumbnail bytes + the forced SEP
        if p == sep:
            u[:, p] = SEP
        else:
            nxt = pick(mix(model.f_head(h)), "thumb"); put(p, nxt); th[:, p - ts] = nxt[:, 0]
        h = feed(model.f_emb(u[:, p:p + 1]) + model.g_pos.weight[p:p + 1][None])[:, -1]
        p += 1
    for k in range(model.NP):
        s = NF + k * P
        e = model.g_emb(u[:, s - P:s]).reshape(R, 1, -1) + model.g_pos.weight[NF + k][None, None]
        hk = model.g2l(feed(e)).view(R, P, -1)
        lc = [None] * len(model.l_blocks)
        for i in range(P):
            put(s + i, pick(mix(local_step(model, lc, u[:, s + i - 1], hk[:, i:i + 1])), "img"))
    img_blk = u[:B, NF:]
    return img_blk[:, model.inv], th


def local_step(model, lc, prev_byte, h_i):
    """One KV-cached local decoder step: input = l_emb(previous byte) + g2l offset vector h_i (R, 1, d_l); lc = per-layer caches of
    the current patch (reset per patch). Same math as run_local on the whole prefix (causal), 1 position per step instead of i+1."""
    x = model.l_emb(prev_byte)[:, None] + h_i
    for j, b in enumerate(model.l_blocks):
        x, lc[j] = _gblock(b, x, lc, j)
    return model.lm_head(model.l_norm(x))[:, -1]


@torch.no_grad()
def sample_hb_kv(model, rows, layout, B, cfg_w, pick, n_img):
    """c3's hybrid_byte.sample_hb with ONE change: the 12-byte local decoder runs KV-cached (local_step) instead of re-running the
    patch prefix every byte. Same draws order / CFG / front; identical math (pilot test T4 checks greedy == forward argmax)."""
    from t2i_core import SEP
    from hybrid_byte import NF as HNF, NFP
    dev = rows.device; R = rows.shape[0]; P = model.P; seq = layout.seq
    Lp = math.ceil(seq / P) * P
    u = torch.zeros(R, Lp, dtype=torch.long, device=dev); u[:, :rows.shape[1]] = rows
    guided = R != B
    caches = [None] * len(model.g_blocks)
    (_, ts, te) = [s for s in layout.segments if s[0] == "thumb"][0]
    sep = layout.sep_pos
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
    while p < HNF:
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
        e = model.g_emb(u[:, (k - 1) * P:k * P]).reshape(R, 1, -1) + model.g_pos.weight[HNF + k - NFP][None, None]
        hk = model.g2l(feed(e)).view(R, P, -1)
        lc = [None] * len(model.l_blocks)
        for i in range(P):
            q = k * P + i
            if q >= seq or t >= n_img:
                break
            nxt = pick(mix(local_step(model, lc, u[:, q - 1], hk[:, i:i + 1])), "img"); put(q, nxt)
            out[:, t] = nxt[:, 0]; t += 1
    return out, th
