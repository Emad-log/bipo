#!/usr/bin/env python3
"""H-Net-style learned dynamic chunking for the IMAGE region of hb64 (prototype, 2026-10-28, CPU only, NOT trained).

Same 12,610-byte stream as hb64 (caption 128 + SEP + 8x8 thumb 192 + SEP + 64x64 RGB). Same split as HybridByte
  front : bytes 0..322 -> one global position PER BYTE (flat, f_emb + g_pos), predicts bytes 1..323 with f_head. UNCHANGED vs hb.
  image : positions t = 323..T-2 (byte 323 = last front byte, so position t predicts byte t+1 = bytes 324..12609).
          encoder (per-byte, causal sliding-window attention) -> router p_t = (1 - cos(q h_{t-1}, k h_t))/2 (H-Net), boundary iff
          p_t > 0.5, t=323 forced -> chunk vectors = encoder state at boundaries -> SAME hb global transformer over
          [323 front tokens] + [chunks] -> dechunk: EMA smoothing over chunks with p (H-Net) + plug back to every byte (latest chunk
          starting <= t) * STE(confidence) + residual(enc h_t) -> decoder (per-byte, sliding window) -> next-byte logits.
  mode="fixed": boundaries every `patch` bytes, p=1 at boundaries (no smoothing): the ARCHITECTURE CONTROL (same enc/dec, no learning
  of boundaries), so learned-vs-fixed is the only difference between the B and C arms.
Exact AR likelihood: every input to the prediction of byte t+1 depends only on bytes <= t (checked in smoke.py).
Routing / dechunk / ratio loss follow goombalab/hnet (MIT, Copyright (c) 2025 brwa-cartesia, see HNET_LICENSE_MIT.txt): dc.py
RoutingModule, DeChunkLayer, hnet.py STE + residual, utils/train.py load_balancing_loss. The Mamba-2 Triton EMA kernel is replaced
by a stable associative (Hillis-Steele) scan in plain torch; outer Mamba-2 layers are replaced by our own Block with a window mask."""
from __future__ import annotations
import math, sys, os
import torch
import torch.nn as nn
import torch.nn.functional as F
sys.path.insert(0, os.environ.get("BM_MODEL", os.path.dirname(os.path.abspath(__file__))))   # BM_MODEL: override the model dir (CPU tests)
from gpt_byte import Config, Block, RMSNorm                                  # noqa: E402

NFP, P0 = 27, 12
NF = NFP * P0                       # 324 (hb constant)
T0 = NF - 1                         # first image-region position (323): always a boundary
RES = 64


class WinBlock(Block):
    """Our pre-norm SwiGLU Block, attention restricted to the last `win` positions (causal sliding window), computed blockwise
    (each block of `win` queries sees its own block + the previous one) so memory is O(L * 2 win), not O(L^2)."""
    def __init__(self, cfg: Config, win: int):
        super().__init__(cfg); self.win = win

    def forward(self, x, mask=None):
        a = self.attn; B, T, C = x.shape; W = self.win
        nb = math.ceil(T / W); Tp = nb * W
        q, k, v = F.pad(a.qkv(self.n1(x)), (0, 0, 0, Tp - T)).view(B, nb, W, 3, a.nH, a.hd).permute(3, 0, 4, 1, 2, 5)  # (3,B,h,nb,W,hd)
        kk = torch.cat([F.pad(k, (0, 0, 0, 0, 1, 0))[:, :, :-1], k], 3)        # previous block + this block: (B,h,nb,2W,hd)
        vv = torch.cat([F.pad(v, (0, 0, 0, 0, 1, 0))[:, :, :-1], v], 3)
        qi = torch.arange(W, device=x.device)[:, None] + W; kj = torch.arange(2 * W, device=x.device)[None]
        m = (kj <= qi) & (kj > qi - W)
        m = m[None].expand(nb, -1, -1).clone(); m[0, :, :W] = False             # block 0 has no previous block
        o = F.scaled_dot_product_attention(q, kk, vv, attn_mask=m)
        o = o.permute(0, 2, 3, 1, 4).reshape(B, Tp, C)[:, :T]
        x = x + a.proj(o)
        return x + self.ffn(self.n2(x))


def band_mask(T, win, dev):                                                       # reference (tests only)
    i = torch.arange(T, device=dev)[:, None]; j = torch.arange(T, device=dev)[None]
    return (j <= i) & (j > i - win)


def ema_scan(z, p):
    """z (B,M,D), p (B,M) in (0,1): out_c = p_c z_c + (1-p_c) out_{c-1}, out_{-1}=0. Associative scan on pairs (a,b) with
    (a1,b1)o(a2,b2) = (a1 a2, a2 b1 + b2); only products of numbers in [0,1] -> stable (the Mamba-2 kernel route is not)."""
    a = (1 - p).unsqueeze(-1); b = p.unsqueeze(-1) * z
    s = 1
    while s < z.shape[1]:
        a_prev = F.pad(a, (0, 0, s, 0), value=1.0)[:, :-s]; b_prev = F.pad(b, (0, 0, s, 0))[:, :-s]
        b = a * b_prev + b; a = a * a_prev; s *= 2
    return b


class STE(torch.autograd.Function):                     # H-Net: forward 1, gradient passes straight through
    @staticmethod
    def forward(ctx, x): return torch.ones_like(x)
    @staticmethod
    def backward(ctx, g): return g


class HNetChunkHybrid(nn.Module):
    def __init__(self, seq=12610, d_global=960, n_global=7, h_global=15, d_out=384, n_enc=2, n_dec=2, h_out=6, win=64,
                 mode="learned", patch=12, ratio=12.0, per_sample=True, min_gap=8, max_gap=48, pos="2d"):
        super().__init__()
        self.seq, self.mode, self.patch, self.ratio = seq, mode, patch, ratio
        # 2026-11-05 position ablation flag. pos="2d" (DEFAULT, = every B result so far): factored row/col/channel embeddings at the byte
        # level AND the chunk level. That is image-geometry-aware, so per the Sept rule ("1D-generic positions, 2D-aware only as a LABELED
        # ablation") every B number so far is the LABELED 2D-aware variant. pos="1d": generic 1D only, mirroring arm A (HybridByte): the
        # chunk level gets one learned row per chunk ORDINAL (like A's g_pos per patch), the byte level gets one learned row per offset
        # (t - 323) mod patch (like A's per-slot g2l). No row/col/channel anywhere. Everything else in B (enc/dec depth, windows) is held fixed.
        assert pos in ("2d", "1d"), pos
        self.pos = pos
        # 2026-10-29 chunk-count control (v2). v1 (2026-10-28) = per_sample=False, min_gap=1, max_gap=0: one image settled at 2.9 B/chunk
        # (4,236 chunks, ~4x the padded global cost of the 1,024-chunk target). v2: ratio loss per IMAGE (each row pulled to N), plus a
        # CAUSAL clamp: at most one boundary per aligned slot of min_gap bytes (the first router boundary in the slot wins) and a forced
        # boundary at the last byte of any aligned max_gap window that has none. Both depend only on bytes <= t, so AR stays exact.
        # Hard bounds per image: chunks <= ceil(L/min_gap) (1,536 at 8) and >= L//max_gap (255 at 48), L = 12,286.
        assert max_gap == 0 or max_gap % max(min_gap, 1) == 0, "max_gap must be a multiple of min_gap"
        self.per_sample, self.min_gap, self.max_gap = per_sample, min_gap, max_gap
        gc = Config(d_model=d_global, n_layers=n_global, n_heads=h_global, max_seq_len=seq, pos_type="learned")
        oc = Config(d_model=d_out, n_layers=1, n_heads=h_out, max_seq_len=seq, pos_type="learned")
        # --- hb-identical front + global (names match HybridByte so hb / hb-S1 weights load with strict=False) ---
        self.f_emb = nn.Embedding(256, d_global); self.f_head = nn.Linear(d_global, 256, bias=False)
        self.g_pos = nn.Embedding(NF, d_global)              # rows 0..322 used (front); hb has 1348 rows, we keep the first 324
        self.g_blocks = nn.ModuleList([Block(gc) for _ in range(n_global)]); self.g_norm = RMSNorm(d_global)
        # --- new image path ---
        self.e_emb = nn.Embedding(256, d_out)
        if pos == "2d":
            self.pos_r, self.pos_c, self.pos_ch = (nn.Embedding(RES, d_out), nn.Embedding(RES, d_out), nn.Embedding(3, d_out))
            self.cpos_r, self.cpos_c, self.cpos_ch = (nn.Embedding(RES, d_global), nn.Embedding(RES, d_global), nn.Embedding(3, d_global))
        else:
            L_img = seq - 1 - T0                                          # image-region positions (12,286 at seq 12,610)
            gap = patch if mode == "fixed" else max(1, min(patch, min_gap or patch))
            self.n_cpos = -(-L_img // gap) + 1                            # max chunks per image (+1 spare row)
            self.pos_b = nn.Embedding(patch, d_out)                       # byte offset mod patch
            self.cpos_k = nn.Embedding(self.n_cpos, d_global)             # chunk ordinal
        self.enc = nn.ModuleList([WinBlock(oc, win) for _ in range(n_enc)]); self.e_norm = RMSNorm(d_out)
        self.q_proj = nn.Linear(d_out, d_out, bias=False); self.k_proj = nn.Linear(d_out, d_out, bias=False)
        self.up = nn.Linear(d_out, d_global, bias=False); self.down = nn.Linear(d_global, d_out, bias=False)
        self.res_proj = nn.Linear(d_out, d_out, bias=False)
        self.dec = nn.ModuleList([WinBlock(oc, win) for _ in range(n_dec)]); self.d_norm = RMSNorm(d_out)
        self.lm_head = nn.Linear(d_out, 256, bias=False)
        self.win = win
        for m in self.modules():
            if isinstance(m, (nn.Linear, nn.Embedding)):
                nn.init.normal_(m.weight, 0.0, 0.02)
        with torch.no_grad():                                 # H-Net inits: identity q/k (p starts ~0 except real changes), zero residual
            self.q_proj.weight.copy_(torch.eye(d_out)); self.k_proj.weight.copy_(torch.eye(d_out)); self.res_proj.weight.zero_()

    @property
    def blocks(self):
        """For train_t2i.add_residual_dropout (2026-11-05 fix: B crashed with AttributeError at --dropout > 0). Global + encoder +
        decoder blocks; a property, not a registered ModuleList, so the state-dict keys are unchanged (old ckpts load)."""
        return list(self.g_blocks) + list(self.enc) + list(self.dec)

    def byte_pos(self, t, dev):
        """(L,) image-region stream positions -> (L, d_out) byte-level position embedding."""
        if self.pos == "2d":
            r, c, ch = self._pix(t, dev)
            return self.pos_r(r) + self.pos_c(c) + self.pos_ch(ch)
        return self.pos_b((t - T0) % self.patch)

    def chunk_pos(self, tc, k, dev):
        """tc chunk start positions, k chunk ordinals (same shape) -> chunk-level position embedding (..., d_global)."""
        if self.pos == "2d":
            rc, cc, chc = self._pix(tc, dev)
            return self.cpos_r(rc) + self.cpos_c(cc) + self.cpos_ch(chc)
        return self.cpos_k(k.clamp_max(self.n_cpos - 1))

    def _pix(self, t, dev):
        """stream position t (>= 322) -> (row, col, channel) of image byte t+... we use the byte AT t (322 = image byte 0)."""
        j = (t - (NF - 2)).clamp_min(0)
        return j // (RES * 3), (j // 3) % RES, j % 3

    def route(self, h, t):
        """h (B,L,d) encoder states at positions t (L,). Returns p (B,L) boundary prob, bmask (B,L) bool."""
        if self.mode == "fixed":
            b = ((t - T0) % self.patch == 0)[None].expand(h.shape[0], -1)
            return b.float(), b
        cos = (F.normalize(self.q_proj(h[:, :-1]), dim=-1) * F.normalize(self.k_proj(h[:, 1:]), dim=-1)).sum(-1)
        p = F.pad(((1 - cos) / 2).clamp(0, 1), (1, 0), value=1.0)
        return p, self.clamp_bounds(p > 0.5)

    def clamp_bounds(self, raw):
        """raw (B,L) router boundaries (index 0 = position T0, always True) -> clamped boundaries. Causal: slot / window membership is
        fixed by position, and each decision looks only at earlier positions of the same slot / window."""
        B, L = raw.shape; bm = raw
        s = self.min_gap
        if s > 1:
            Lp = -(-L // s) * s
            r = F.pad(bm, (0, Lp - L)).view(B, -1, s)
            bm = (r & (r.long().cumsum(-1) == 1)).reshape(B, Lp)[:, :L]
        g = self.max_gap
        if g:
            Lp = -(-L // g) * g
            r = F.pad(bm, (0, Lp - L)).view(B, -1, g)
            last = torch.zeros(g, dtype=torch.bool, device=raw.device); last[-1] = True
            force = last & (r.long().cumsum(-1) == 0)                       # last byte of a window with no boundary yet
            bm = (r | force).reshape(B, Lp)[:, :L]
        return bm

    def forward(self, idx, return_aux=False):
        """idx (B, n) INPUT bytes 0..n-1 (trainer convention: x[:, :-1]); logits (B, n, 256), logit i predicts byte i+1.
        (2026-10-29: was 'pass the full stream, get T-1 logits'; same math, now the HybridByte / trainer calling convention.)"""
        B, T = idx.shape; dev = idx.device
        assert T > T0, "image path needs the stream past byte 323 (front-only calls: use HybridByte)"
        # 1) encoder over image-region positions t = 323..n-1 (input byte t, predicts t+1)
        t = torch.arange(T0, T, device=dev)
        x = self.e_emb(idx[:, T0:T]) + self.byte_pos(t, dev)[None]
        L = x.shape[1]; m = None
        for b in self.enc:
            x = b(x, m)
        h = self.e_norm(x)
        # 2) route + chunk (pad chunks to max count; pads sit at the end so causality keeps them out of real chunks)
        p, bm = self.route(h, t)
        nchunk = bm.sum(1)
        if self.mode == "fixed":   # 2026-11-06: static chunk count/order (no data-dependent int -> no torch.compile graph break). Same
            M = -(-L // self.patch)  # values as the argsort below: boundaries sit at offsets 0, patch, 2*patch, ... of the image region
            order = torch.arange(0, L, self.patch, device=dev)[None].expand(B, -1)
        else:
            M = int(nchunk.max())
            order = torch.argsort(torch.arange(L, device=dev)[None] + (~bm).long() * L, dim=1)[:, :M]   # boundary positions first, in order
        hc = torch.gather(h, 1, order[..., None].expand(-1, -1, h.shape[-1]))
        tc = t[order]                                                            # (B,M) chunk start positions
        kc = torch.arange(M, device=dev)[None].expand(B, -1)                     # chunk ordinals (pads past nchunk are never read)
        zc = self.up(hc) + self.chunk_pos(tc, kc, dev)
        # 3) one global causal transformer over 323 front tokens + chunks (exactly hb's g_blocks)
        xf = self.f_emb(idx[:, :T0]) + self.g_pos.weight[:T0][None]
        g = torch.cat([xf, zc.to(xf.dtype)], 1)
        for blk in self.g_blocks:
            g, _ = blk(g, None, None)
        g = self.g_norm(g)
        lf = self.f_head(g[:, :T0])                                              # predicts bytes 1..323
        zo = self.down(g[:, T0:])                                                # (B,M,d_out)
        # 4) dechunk: EMA smoothing over chunks with their p, plug back, STE confidence, residual
        pc = torch.gather(p, 1, order).clamp(1e-4, 1 - 1e-4) if self.mode == "learned" else torch.ones(B, M, device=dev)
        zs = ema_scan(zo.float(), pc.float()) if self.mode == "learned" else zo.float()
        back = (bm.long().cumsum(1) - 1)                                          # latest chunk starting <= t
        y = torch.gather(zs, 1, back[..., None].expand(-1, -1, zs.shape[-1]))
        conf = torch.where(bm, p, 1 - p).unsqueeze(-1)
        y = y * STE.apply(conf) + self.res_proj(h).float()
        x = y.to(h.dtype)
        for b in self.dec:
            x = b(x, m)
        li = self.lm_head(self.d_norm(x))                                        # predicts bytes 324..T-1
        logits = torch.cat([lf.to(li.dtype), li], 1)                            # (B, n, 256) for bytes 1..n
        if self.training and self.mode == "learned":                             # read by train_hn's loss hook (learned chunks only, no
            self.last_ratio_loss = self.ratio_loss(p, bm); self.last_nchunk = nchunk.detach()   # compile). Fixed: ratio loss is 0 by
                                                                                 # definition, so no side effect -> B can be compiled (11-06)
        if not return_aux:
            return logits, None, None
        return logits, None, {"p": p, "bmask": bm, "nchunk": nchunk, "ratio_loss": self.ratio_loss(p, bm)}

    def ratio_loss(self, p, bm):
        """goombalab/hnet utils/train.py load_balancing_loss, image-region only, first forced boundary excluded."""
        if self.mode == "fixed":
            return torch.zeros((), device=p.device)
        N = self.ratio
        if self.per_sample:                     # v2: F, G per image, loss averaged over images (no image can hide behind the batch mean)
            F_ = bm[:, 1:].float().mean(1); G = p[:, 1:].float().mean(1)
        else:                                   # v1 / H-Net: batch-level F, G
            F_ = bm[:, 1:].float().mean(); G = p[:, 1:].float().mean()
        return (((1 - F_) * (1 - G) + F_ * G * (N - 1)) * N / (N - 1)).mean()
