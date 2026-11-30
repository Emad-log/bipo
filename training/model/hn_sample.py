#!/usr/bin/env python3
"""AR sampler for hnet_chunk.HNetChunkHybrid (2026-10-29). Same interface as hybrid_byte.sample_hb:
    sample_hn(model, rows, layout, B, cfg_w, pick, n_img) -> (img (B, n_img), thumb (B, thumb_bytes))
rows (R, PREFIX) = caption+SEP prefixes, R = 2B with CFG null rows (cond first, then null), pick(logits, kind) -> (B,1) bytes.
Per sampled byte, O(1) work per row:
  front (bytes PREFIX..323): global transformer with a KV cache, f_head (as sample_hb; byte 323 is NOT a global token, as in forward)
  image positions t = 323..T-2: encoder step (window KV cache, last `win` keys) -> router p vs the previous encoder state -> causal clamp
  (min_gap slot / max_gap window state per row, exactly HNetChunkHybrid.clamp_bounds) -> on a boundary (per row; rows differ) one global
  step for those rows only (preallocated ragged KV cache, per-row length) -> EMA dechunk state -> y = ema + res_proj(h) -> decoder step
  (window KV cache) -> lm_head -> byte t+1.
record=True (no CFG) also returns the per-position logits (R, T-1, 256) and the boundary mask (R, L) so a test can check them against a
teacher-forced forward on the sampled stream.
2026-11-14 r2 (same bytes out, bit for bit; smoke/test_eval_guard.py checks old vs new): fixed mode makes no host sync per byte any
more (the boundary is j % patch on the host, not torch.nonzero; the global cache length is tracked on the host while every row steps
together, not int(pos.max())), positions come from one arange instead of a torch.tensor per byte, and eval_guard.check() runs every
256 bytes (SIGTERM -> EvalAbort, BR_EVAL_TIMEOUT_S -> EvalTimeout). The sampler is bound by ~260 small kernel launches per byte on a
GPU (that is why the GPU showed ~1% while one CPU core was at 100%); removing the syncs lets the CPU queue ahead of the GPU."""
from __future__ import annotations
import math
import torch
import torch.nn.functional as F
import hnet_chunk as HC
import eval_guard as EG   # 2026-11-14 r2: SIGTERM / timeout check every EG.CHECK_EVERY bytes


def _win_step(blk, x, cache, W):
    """One WinBlock step: x (R,1,C); cache (k,v) (R,h,<=W-1,hd) of earlier positions; keeps the last W-1 for the next step."""
    a = blk.attn; R, n, C = x.shape
    q, k, v = a.qkv(blk.n1(x)).view(R, n, 3, a.nH, a.hd).permute(2, 0, 3, 1, 4)
    if cache is not None:
        k = torch.cat([cache[0], k], 2); v = torch.cat([cache[1], v], 2)
    k, v = k[:, :, -W:], v[:, :, -W:]                                    # window: keys t-W+1..t
    o = F.scaled_dot_product_attention(q, k, v)
    x = x + a.proj(o.transpose(1, 2).reshape(R, n, C))
    return x + blk.ffn(blk.n2(x)), (k[:, :, -(W - 1):], v[:, :, -(W - 1):]) if W > 1 else (k[:, :, :0], v[:, :, :0])


class _GCache:
    """Ragged global KV cache: per layer K, V (R, h, Lmax, hd), per-row length."""
    def __init__(self, model, R, Lmax, dev, dtype):
        a = model.g_blocks[0].attn
        self.K = [torch.zeros(R, a.nH, Lmax, a.hd, device=dev, dtype=dtype) for _ in model.g_blocks]
        self.V = [torch.zeros_like(k) for k in self.K]
        self.n = torch.zeros(R, dtype=torch.long, device=dev); self.m = model
        self.nh = 0; self.uniform = True       # host copy of the (equal) per-row length while every step covers all rows

    def step(self, x, S, all_rows=False):
        """x (|S|, n, C) new global tokens for rows S (LongTensor); returns g_norm(out) (|S|, n, C). all_rows=True: S is every row
        (then the length is known on the host and no device->host sync is needed)."""
        n = x.shape[1]; pos = self.n[S][:, None] + torch.arange(n, device=x.device)[None]          # (|S|, n)
        if all_rows and self.uniform:
            top = self.nh + n; self.nh += n
        else:
            self.uniform = False; top = int(pos.max()) + 1
        for i, blk in enumerate(self.m.g_blocks):
            a = blk.attn; Rs, _, C = x.shape
            q, k, v = a.qkv(blk.n1(x)).view(Rs, n, 3, a.nH, a.hd).permute(2, 0, 3, 1, 4)
            Ki, Vi = self.K[i], self.V[i]
            Ki[S[:, None], :, pos] = k.transpose(1, 2).to(Ki.dtype); Vi[S[:, None], :, pos] = v.transpose(1, 2).to(Vi.dtype)
            kk, vv = Ki[S, :, :top], Vi[S, :, :top]
            mask = (torch.arange(top, device=x.device)[None, None] <= pos[:, :, None])[:, None]      # (|S|,1,n,top)
            o = F.scaled_dot_product_attention(q, kk.to(q.dtype), vv.to(q.dtype), attn_mask=mask)
            x = x + a.proj(o.transpose(1, 2).reshape(Rs, n, C))
            x = x + blk.ffn(blk.n2(x))
        self.n[S] += n
        return self.m.g_norm(x)


@torch.no_grad()
def sample_hn(model, rows, layout, B, cfg_w, pick, n_img, record=False):
    from t2i_core import SEP
    m = model; dev = rows.device; R = rows.shape[0]; seq = layout.seq; T0 = HC.T0
    assert seq == m.seq, (seq, m.seq)
    guided = R != B
    (_, ts, te) = [s for s in layout.segments if s[0] == "thumb"][0]
    sep = layout.sep_pos; img0 = [s for s in layout.segments if s[0] == "img"][0][1]
    assert img0 == sep + 1 == T0 - 1, (img0, sep)                       # stream byte 322 = image byte 0
    u = torch.zeros(R, seq, dtype=torch.long, device=dev); u[:, :rows.shape[1]] = rows
    out = torch.empty(B, n_img, dtype=torch.long, device=dev); th = torch.empty(B, te - ts, dtype=torch.long, device=dev)
    L = seq - 1 - T0
    maxc = L if m.mode == "learned" and m.min_gap <= 1 else (-(-L // max(m.min_gap, 1)) if m.mode == "learned" else -(-L // m.patch))
    wdt = next(m.parameters()).dtype
    G = _GCache(m, R, T0 + maxc + 1, dev, wdt)
    ALL = torch.arange(R, device=dev)
    rec = torch.zeros(R, seq - 1, 256, device=dev) if record else None
    tpos = torch.arange(seq, device=dev)                                 # positions (one tensor, sliced per byte)
    fixed = m.mode == "fixed"
    bm_rec = torch.zeros(R, L, dtype=torch.bool, device=dev) if record else None

    def put(p, nxt):
        u[:, p] = torch.cat([nxt, nxt])[:, 0] if guided else nxt[:, 0]

    def mix(lg):
        lg = lg.float()
        return lg[B:] + cfg_w * (lg[:B] - lg[B:]) if guided else lg

    def emit(p, lg):                                                     # lg (R,256) predicts stream byte p
        if record:
            rec[:, p - 1] = lg.float()
        if p == sep:
            u[:, p] = SEP; return
        kind = "thumb" if ts <= p < te else "img"
        nxt = pick(mix(lg), kind); put(p, nxt)
        if kind == "thumb":
            th[:, p - ts] = nxt[:, 0]
        elif p - img0 < n_img:
            out[:, p - img0] = nxt[:, 0]

    # ---- front: global KV cache over bytes 0..322, f_head predicts bytes up to 323
    p = rows.shape[1]
    if record:                                                           # logits for bytes 1..p-1 (forced prefix), for the check
        g = G.step(m.f_emb(u[:, :p]) + m.g_pos.weight[:p][None], ALL, True); rec[:, :p - 1] = m.f_head(g[:, :p - 1]).float()
        h = g[:, -1]
    else:
        h = G.step(m.f_emb(u[:, :p]) + m.g_pos.weight[:p][None], ALL, True)[:, -1]
    while p <= T0:                                                       # predict bytes p = PREFIX..323
        emit(p, m.f_head(h))
        if p < T0:
            h = G.step(m.f_emb(u[:, p:p + 1]) + m.g_pos.weight[p:p + 1][None], ALL, True)[:, -1]
        p += 1
    # ---- image path: positions t = 323..seq-2 predict bytes t+1
    W = m.win; ec = [None] * len(m.enc); dc = [None] * len(m.dec)
    ema = torch.zeros(R, m.down.out_features, device=dev, dtype=torch.float32)
    nch = torch.zeros(R, dtype=torch.long, device=dev)                  # chunks so far per row (1D-pos chunk ordinal)
    hprev = None; slot_has = torch.zeros(R, dtype=torch.bool, device=dev); win_has = torch.zeros_like(slot_has)
    for t in range(T0, seq - 1):
        if t + 1 - img0 >= n_img and not record:
            break
        j = t - T0
        if j % EG.CHECK_EVERY == 0:
            EG.check(f"sample byte {j}", sampling=True)
        x = (m.e_emb(u[:, t]) + m.byte_pos(tpos[t:t + 1], dev))[:, None]
        for i, blk in enumerate(m.enc):
            x, ec[i] = _win_step(blk, x, ec[i], W)
        h = m.e_norm(x)[:, 0]
        if fixed:
            p_ = None; bm = torch.full((R,), j % m.patch == 0, device=dev) if record else None
        else:
            if hprev is None:
                p_ = torch.ones(R, device=dev, dtype=h.dtype)
            else:
                cos = (F.normalize(m.q_proj(hprev), dim=-1) * F.normalize(m.k_proj(h), dim=-1)).sum(-1)
                p_ = ((1 - cos) / 2).clamp(0, 1)
            bm = p_ > 0.5
            if m.min_gap > 1:
                if j % m.min_gap == 0:
                    slot_has[:] = False
                bm = bm & ~slot_has; slot_has |= bm
            if m.max_gap:
                if j % m.max_gap == 0:
                    win_has[:] = False
                if j % m.max_gap == m.max_gap - 1:
                    bm = bm | ~win_has
                win_has |= bm
        hprev = h
        if fixed:                                                        # every row has a boundary at the same j: no sync
            S = ALL if j % m.patch == 0 else None
        else:
            S = torch.nonzero(bm).flatten()
            S = S if S.numel() else None
        if S is not None:
            tc = torch.full((S.numel(),), t, device=dev)
            zc = m.up(h[S]) + m.chunk_pos(tc, nch[S], dev); nch[S] += 1
            zo = m.down(G.step(zc[:, None], S, fixed)[:, 0]).float()
            if m.mode == "learned":
                pc = p_[S].float().clamp(1e-4, 1 - 1e-4)[:, None]
                ema[S] = pc * zo + (1 - pc) * ema[S]
            else:
                ema[S] = zo
        y = (ema + m.res_proj(h).float()).to(h.dtype)[:, None]
        for i, blk in enumerate(m.dec):
            y, dc[i] = _win_step(blk, y, dc[i], W)
        lg = m.lm_head(m.d_norm(y))[:, 0]
        if record:
            bm_rec[:, j] = bm
        emit(t + 1, lg)
    if record:
        return out, th, u, rec, bm_rec
    return out, th
