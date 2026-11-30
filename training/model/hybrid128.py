#!/usr/bin/env python3
"""Hybrid byte model at 128x128 (2026-10-14 scoping). PURE BYTES, one stream:
  [NUL pad + caption 128][SEP][8x8 thumb 192][SEP][128x128 RGB raster 49,152] = 49,474 bytes.
  front : bytes 0..321 (caption, SEP, thumb, SEP) -> one global position PER BYTE (flat), f_head predicts bytes 1..321.
  image : bytes 322.. -> fixed P-byte patches (default P=24 = 8 pixels, 16 patches per image row, 2,048 patches), pixel-aligned.
          global input of patch k = in_proj(concat of 80-d byte embeddings of patch k-1) (patch -1 = front bytes 298..321);
          local decoder (same as MegaByte/hb) predicts the P bytes of patch k from g2l(global_k).
  Global length 322 + 2,048 = 2,370 positions. Exact AR likelihood; interface = GPTByte (logits for bytes 1..T).
from_hb(): warm start from the 64x64 hybrid (hb): front + global blocks + local decoder copied; in_proj = [0.5 I, 0.5 I] over two
hb 12-byte sub-patch embeddings; g2l = hb's 12-position projection tiled twice; image patch positions = hb rows, row r <- r//2."""
from __future__ import annotations
import math
import torch
import torch.nn as nn
import torch.nn.functional as F
from gpt_byte import Config, Block, RMSNorm
from megabyte import _gblock

NF = 322


class Hybrid128(nn.Module):
    def __init__(self, seq=49474, d_global=960, n_global=7, h_global=15, d_local=384, n_local=4, h_local=6, patch=24, e_byte=80):
        super().__init__()
        self.P, self.seq, self.e = patch, seq, e_byte
        assert (seq - NF) % patch == 0
        self.NP = (seq - NF) // patch
        self.f_emb = nn.Embedding(256, d_global); self.f_head = nn.Linear(d_global, 256, bias=False)
        self.g_emb = nn.Embedding(256, e_byte); self.in_proj = nn.Linear(patch * e_byte, d_global, bias=False)
        self.g_pos = nn.Embedding(NF + self.NP, d_global)
        gc = Config(d_model=d_global, n_layers=n_global, n_heads=h_global, max_seq_len=NF + self.NP, pos_type="learned")
        self.g_blocks = nn.ModuleList([Block(gc) for _ in range(n_global)]); self.g_norm = RMSNorm(d_global)
        self.g2l = nn.Linear(d_global, patch * d_local, bias=False)
        self.l_emb = nn.Embedding(256, d_local); self.l_start = nn.Parameter(torch.zeros(d_local))
        lc = Config(d_model=d_local, n_layers=n_local, n_heads=h_local, max_seq_len=patch, pos_type="learned")
        self.l_blocks = nn.ModuleList([Block(lc) for _ in range(n_local)]); self.l_norm = RMSNorm(d_local)
        self.lm_head = nn.Linear(d_local, 256, bias=False)
        for m in self.modules():
            if isinstance(m, (nn.Linear, nn.Embedding)):
                nn.init.normal_(m.weight, 0.0, 0.02)
        self.arch, self.pos_type = "hybrid128", "learned"

    @property
    def blocks(self):
        return list(self.g_blocks) + list(self.l_blocks)

    def patch_in(self, pb):                       # pb (R, n, P) bytes -> (R, n, d)
        R, n, P = pb.shape
        return self.in_proj(self.g_emb(pb).reshape(R, n, P * self.e))

    def local_in(self, u, prev_last):
        first = self.l_emb(prev_last)
        return torch.cat([first[:, None], self.l_emb(u[:, :-1])], 1) if u.shape[1] > 1 else first[:, None]

    def run_local(self, x):
        for b in self.l_blocks:
            x, _ = b(x, None, None)
        return self.lm_head(self.l_norm(x))

    def forward(self, idx, targets=None, **kw):
        B, T = idx.shape
        if T <= NF - 1:
            g = self.f_emb(idx) + self.g_pos.weight[:T][None]
            for b in self.g_blocks:
                g, _ = b(g, None, None)
            return self.f_head(self.g_norm(g)), None, None
        P = self.P; n = math.ceil((T + 1 - NF) / P); L = NF + n * P
        u = F.pad(idx, (0, L - T))
        img = u[:, NF:].view(B, n, P)
        prevp = torch.cat([u[:, NF - P:NF].view(B, 1, P), img[:, :-1]], 1)
        x = torch.cat([self.f_emb(u[:, :NF]), self.patch_in(prevp)], 1) + self.g_pos.weight[:NF + n][None]
        for b in self.g_blocks:
            x, _ = b(x, None, None)
        g = self.g_norm(x)
        lf = self.f_head(g[:, :NF - 1])                                           # bytes 1..321
        h = self.g2l(g[:, NF:]).reshape(B * n, P, -1)
        prev = u[:, NF - 1:L - 1].view(B, n, P)[:, :, 0].reshape(-1)              # byte before each patch
        lp = self.run_local(self.local_in(img.reshape(B * n, P), prev) + h).view(B, n * P, 256)
        return torch.cat([lf.to(lp.dtype), lp], 1)[:, :T], None, None


def from_hb(hb_state, **kw):
    """Hybrid128 initialised from a 64x64 HybridByte state dict (P=24 only)."""
    m = Hybrid128(**kw); st = m.state_dict(); s = {k: v.float() for k, v in hb_state.items()}
    P, d = m.P, st["f_emb.weight"].shape[1]; assert P == 24
    for k in st:
        if k.startswith(("g_blocks.", "g_norm.", "f_emb.", "f_head.", "l_emb.", "l_start", "l_blocks.", "l_norm.", "lm_head.", "g_emb.")):
            assert s[k].shape == st[k].shape, k; st[k] = s[k].clone()
    e12 = s["g_emb.weight"].shape[1] * 12; assert e12 == d
    w = torch.zeros(d, P * m.e); w[:, :e12] = 0.5 * torch.eye(d); w[:, e12:] = 0.5 * torch.eye(d); st["in_proj.weight"] = w
    st["g2l.weight"] = s["g2l.weight"].repeat(2, 1)
    gp = st["g_pos.weight"]; hp = s["g_pos.weight"]; gp[:NF] = hp[:NF]
    for k in range(m.NP):
        r, c = divmod(k, 16); gp[NF + k] = hp[324 + min((r // 2) * 16 + c, 1023)]
    m.load_state_dict(st, strict=True)
    return m


@torch.no_grad()
def sample_h128(model, rows, B, cfg_w, pick, n_img, thumb_bytes=192):
    """AR sampler, global KV cache. rows (R, 129) caption+SEP (R=2B with CFG null rows). Returns (img (B,n_img), thumb (B,192))."""
    from t2i_core import SEP
    dev = rows.device; R = rows.shape[0]; P = model.P; guided = R != B
    u = torch.zeros(R, model.seq, dtype=torch.long, device=dev); u[:, :rows.shape[1]] = rows
    caches = [None] * len(model.g_blocks)
    out = torch.empty(B, n_img, dtype=torch.long, device=dev); th = torch.empty(B, thumb_bytes, dtype=torch.long, device=dev)
    ts = rows.shape[1]; sep = ts + thumb_bytes

    def feed(x):
        for i, b in enumerate(model.g_blocks):
            x, caches[i] = _gblock(b, x, caches, i)
        return model.g_norm(x)

    def mix(lg):
        lg = lg.float(); return lg[B:] + cfg_w * (lg[:B] - lg[B:]) if guided else lg

    def put(p, nxt):
        u[:, p] = torch.cat([nxt, nxt])[:, 0] if guided else nxt[:, 0]
    p = ts
    h = feed(model.f_emb(u[:, :p]) + model.g_pos.weight[:p][None])[:, -1]
    while p < NF:
        if p == sep:
            u[:, p] = SEP
        else:
            nxt = pick(mix(model.f_head(h)), "thumb"); put(p, nxt); th[:, p - ts] = nxt[:, 0]
        h = feed(model.f_emb(u[:, p:p + 1]) + model.g_pos.weight[p:p + 1][None])[:, -1]
        p += 1
    t = 0
    for k in range(model.NP):
        if t >= n_img:
            break
        s0 = NF + k * P
        e = model.patch_in(u[:, s0 - P:s0].view(R, 1, P)) + model.g_pos.weight[NF + k][None, None]
        hk = model.g2l(feed(e)).view(R, P, -1)
        for i in range(P):
            if t >= n_img:
                break
            x = model.local_in(u[:, s0:s0 + i + 1], u[:, s0 - 1]) + hk[:, :i + 1]
            nxt = pick(mix(model.run_local(x)[:, -1]), "img"); put(s0 + i, nxt); out[:, t] = nxt[:, 0]; t += 1
    return out, th
