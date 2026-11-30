#!/usr/bin/env python3
"""MegaByte-style hierarchical byte model (2026-10-12 test). PURE BYTES: vocab = 256 byte values, input and output are the same
one raw byte stream as the flat model (caption 128 B + SEP + 8x8 thumb 192 B + SEP + 64x64 RGB = 12,610 B). Nothing image- or
text-specific: the stream is cut into FIXED 12-byte patches by position only (no learned/tokenizer boundaries).
  global: causal transformer over patches; input of patch k = concat of the byte embeddings of patch k-1 (patch -1 = learned pad)
  local : causal transformer inside each patch (12 positions); input i = emb(byte kP+i-1) + proj(global_k)[i]
=> p(byte j) depends only on bytes < j (exact AR likelihood, same bits/dim definition as the flat model).
Interface = GPTByte's teacher-forced forward: model(idx (B,T)) -> (logits (B,T,256) for idx's next bytes, None, None)."""
from __future__ import annotations
import math
import torch
import torch.nn as nn
import torch.nn.functional as F
from gpt_byte import Config, Block, RMSNorm


class MegaByte(nn.Module):
    def __init__(self, seq, d_global=768, n_global=5, h_global=12, d_local=256, n_local=4, h_local=4, patch=12):
        super().__init__()
        self.P, self.seq = patch, seq
        self.K = math.ceil(seq / patch)
        assert d_global % patch == 0
        self.e_g = d_global // patch
        self.g_emb = nn.Embedding(256, self.e_g)
        self.g_pos = nn.Embedding(self.K, d_global)
        self.g_pad = nn.Parameter(torch.zeros(d_global))
        gc = Config(d_model=d_global, n_layers=n_global, n_heads=h_global, max_seq_len=self.K, pos_type="learned")
        self.g_blocks = nn.ModuleList([Block(gc) for _ in range(n_global)])
        self.g_norm = RMSNorm(d_global)
        self.g2l = nn.Linear(d_global, patch * d_local, bias=False)
        self.l_emb = nn.Embedding(256, d_local)
        self.l_start = nn.Parameter(torch.zeros(d_local))
        lc = Config(d_model=d_local, n_layers=n_local, n_heads=h_local, max_seq_len=patch, pos_type="learned")
        self.l_blocks = nn.ModuleList([Block(lc) for _ in range(n_local)])
        self.l_norm = RMSNorm(d_local)
        self.lm_head = nn.Linear(d_local, 256, bias=False)
        self.pos_type = "learned"
        self.apply(self._init)
        self.arch = "megabyte"

    @staticmethod
    def _init(m):
        if isinstance(m, (nn.Linear, nn.Embedding)):
            nn.init.normal_(m.weight, 0.0, 0.02)

    @property
    def blocks(self):                       # for add_residual_dropout (not a registered module list -> no duplicate state keys)
        return list(self.g_blocks) + list(self.l_blocks)

    def global_in(self, u):
        """u (B, K*P) bytes -> global inputs (B, K, d_g): position k sees patch k-1."""
        B = u.shape[0]; K = u.shape[1] // self.P
        e = self.g_emb(u).view(B, K, self.P * self.e_g)
        e = torch.cat([self.g_pad.view(1, 1, -1).expand(B, 1, -1).to(e.dtype), e[:, :-1]], 1)
        return e + self.g_pos.weight[:K][None].to(e.dtype)

    def local_in(self, u, prev_last):
        """u (N, n<=P) bytes of patch prefix, prev_last (N,) last byte of the previous patch or -1 -> (N, n, d_l) shifted embeddings."""
        N = u.shape[0]
        first = torch.where((prev_last >= 0)[:, None], self.l_emb(prev_last.clamp_min(0)), self.l_start[None].to(self.l_emb.weight.dtype))
        return torch.cat([first[:, None], self.l_emb(u[:, :-1])], 1) if u.shape[1] > 1 else first[:, None]

    def run_local(self, x):
        for b in self.l_blocks:
            x, _ = b(x, None, None)
        return self.lm_head(self.l_norm(x))

    def forward(self, idx, targets=None, **kw):
        B, T = idx.shape
        Lp = math.ceil((T + 1) / self.P) * self.P
        u = F.pad(idx, (0, Lp - T))                                         # pad bytes only ever feed predictions we discard
        K = Lp // self.P
        g = self.global_in(u)
        for b in self.g_blocks:
            g, _ = b(g, None, None)
        g = self.g2l(self.g_norm(g)).view(B * K, self.P, -1)
        up = u.view(B * K, self.P)
        prev = torch.cat([torch.full((B, 1), -1, device=u.device, dtype=u.dtype), u.view(B, K, self.P)[:, :-1, -1]], 1).reshape(-1)
        x = self.local_in(up, prev) + g
        lg = self.run_local(x).view(B, Lp, 256)                              # lg[:, j] = p(u[j] | u[<j])
        return lg[:, 1:T + 1], None, None


@torch.no_grad()
def sample_mb(model, rows, layout, B, cfg_w, pick, n_img):
    """Generic AR sampler over the layout segments. rows (R, PREFIX) forced prefix (R = B or 2B with the null rows for CFG).
    pick(logits (B,256), kind) -> (B,1) sampled byte. Returns (img (B,n_img), thumb (B, 3T^2))."""
    from t2i_core import SEP
    dev = rows.device; R = rows.shape[0]; P = model.P; seq = layout.seq
    Lp = math.ceil(seq / P) * P
    u = torch.zeros(R, Lp, dtype=torch.long, device=dev)
    u[:, :rows.shape[1]] = rows
    guided = R != B
    K = Lp // P
    caches = [None] * len(model.g_blocks)
    gpos = [0]

    def gstep(k_to):                                                       # advance global through patch positions [gpos, k_to]
        k0 = gpos[0]
        if k_to < k0:
            return
        e = model.global_in(u[:, :(k_to + 1) * P])[:, k0:k_to + 1]
        x = e
        for i, b in enumerate(model.g_blocks):
            x, caches[i] = _gblock(b, x, caches, i)
        hs = model.g2l(model.g_norm(x)).view(R, k_to + 1 - k0, P, -1)
        for j in range(k_to + 1 - k0):
            H[k0 + j] = hs[:, j]
        gpos[0] = k_to + 1

    H = {}
    out = torch.empty(B, n_img, dtype=torch.long, device=dev)
    th = torch.empty(B, layout.thumb_bytes, dtype=torch.long, device=dev)
    t = 0
    for kind, s, e in layout.segments[1:]:
        if kind == "sep":
            u[:, s] = SEP; continue
        for p in range(s, e):
            k, i = divmod(p, P)
            gstep(k)
            prev = u[:, k * P - 1] if k > 0 else torch.full((R,), -1, device=dev, dtype=torch.long)
            x = model.local_in(u[:, k * P:k * P + i + 1], prev) + H[k][:, :i + 1]
            lg = model.run_local(x)[:, -1].float()
            if guided:
                lg = lg[B:] + cfg_w * (lg[:B] - lg[B:])
            nxt = pick(lg, kind)
            u[:, p] = torch.cat([nxt, nxt])[:, 0] if guided else nxt[:, 0]
            if kind == "thumb":
                th[:, p - s] = nxt[:, 0]
            else:
                out[:, t] = nxt[:, 0]; t += 1
                if t >= n_img:
                    break
            if k in H and i == P - 1:
                del H[k]
    return out, th


def _gblock(blk, x, caches, i):
    """One global block over new patch positions x (R, n, d) with a growing KV cache (no RoPE: learned positions)."""
    a = blk.attn; R, n, C = x.shape
    h = blk.n1(x)
    q, k, v = a.qkv(h).view(R, n, 3, a.nH, a.hd).permute(2, 0, 3, 1, 4)
    if caches[i] is not None:
        k = torch.cat([caches[i][0], k], 2); v = torch.cat([caches[i][1], v], 2)
    L = k.shape[2]
    qi = torch.arange(L - n, L, device=x.device)[:, None]; kj = torch.arange(L, device=x.device)[None]
    o = F.scaled_dot_product_attention(q, k, v, attn_mask=(kj <= qi))
    x = x + a.proj(o.transpose(1, 2).reshape(R, n, C))
    return x + blk.ffn(blk.n2(x)), (k, v)
