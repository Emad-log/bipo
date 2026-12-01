#!/usr/bin/env python3
"""Byte layout + fast sampler for the byte-level text-to-image run.

One sequence, one vocabulary (256 byte values), tokenizer-free in the sense of MegaByte and BLT (no learned tokenizer, codec or outside pretrained parts):
    [PAD x (CAP_MAX - len)] [caption UTF-8 bytes] [SEP] [64*64*3 raw RGB bytes, raster order or bottom_up (rows reversed), see to_stream]
(Layout below adds two optional variants: caption repeat, and thumbnail first = [cap block][8x8 RGB thumbnail][SEP][image].)
Captions are variable length and LEFT-padded with NUL so the image always starts at the same position
(fixed tensor shapes for torch.compile). Empty caption = the "null" prompt used for classifier-free guidance.
Loss targets: caption bytes + SEP + image bytes (pad positions are never targets); image-only is a flag.
"""
from __future__ import annotations
import numpy as np
import torch
import torch.nn.functional as F
from gpt_byte import apply_rope

PAD, SEP = 0x00, 0x0A                    # NUL pad, newline separator ("caption\n<pixels>")
CAP_MAX = 128                            # caption byte budget
import os as _os
RES = int(_os.environ.get("BYTE_RES", "64"))   # 2026-10-14: image side (64 default; 128 for the 128x128 hybrid). Set BEFORE import.
IMG_BYTES = RES * RES * 3                # 12,288 at 64
PREFIX = CAP_MAX + 1                     # caption slot + SEP
SEQ = PREFIX + IMG_BYTES                 # 12,417 -> model input length 12,416 = 97 x 128


def encode_captions(caps, device="cpu"):
    """list[str] -> (B, PREFIX) long, left-padded, SEP last; plus bool mask of real caption bytes."""
    rows, masks = [], []
    for c in caps:
        b = c.encode("utf-8")
        if len(b) > CAP_MAX:
            raise ValueError(f"caption longer than {CAP_MAX} bytes: {c!r}")
        if PAD in b or SEP in b:
            raise ValueError("caption may not contain NUL or newline")
        rows.append(bytes([PAD]) * (CAP_MAX - len(b)) + b + bytes([SEP]))
        masks.append([False] * (CAP_MAX - len(b)) + [True] * len(b) + [False])
    x = torch.tensor([list(r) for r in rows], dtype=torch.long)
    return x.to(device), torch.tensor(masks, dtype=torch.bool).to(device)


def target_weights(cap_mask, caption_weight=1.0):
    """Per-target weights for x[:, 1:] given caption mask over the prefix (B, PREFIX).
    Targets are positions 1..SEQ-1: caption bytes (w=caption_weight), SEP (w=caption_weight), image (w=1), pads (0)."""
    B = cap_mask.shape[0]
    w = torch.zeros(B, SEQ, device=cap_mask.device)
    w[:, :CAP_MAX] = cap_mask[:, :CAP_MAX].float() * caption_weight
    w[:, CAP_MAX] = caption_weight
    w[:, PREFIX:] = 1.0
    return w[:, 1:]


def joint_loss(logits, x, wts):
    """logits (B, SEQ-1, 256) for inputs x[:, :-1]; returns (weighted mean CE, image CE nats, caption CE nats/byte)."""
    ce = F.cross_entropy(logits.float().reshape(-1, 256), x[:, 1:].reshape(-1), reduction="none").view(x.shape[0], -1)
    loss = (ce * wts).sum() / wts.sum().clamp_min(1)
    img = ce[:, PREFIX - 1:].mean()
    capw = (wts[:, :PREFIX - 1] > 0).float()
    cap = (ce[:, :PREFIX - 1] * capw).sum() / capw.sum().clamp_min(1)
    return loss, img.detach(), cap.detach()


@torch.no_grad()
def eval_nll(model, x, cap_mask, bs=16):
    """Teacher-forced exact AR NLL per row. Returns (image nats (N,), caption nats (N,), caption bytes (N,)) on CPU.
    Caption nats cover the caption bytes + SEP (what the joint loss trains)."""
    img, cap, nb = [], [], []
    for b in range(0, len(x), bs):
        xb, mb = x[b:b + bs], cap_mask[b:b + bs]
        lg, _, _ = model(xb[:, :-1])
        ce = F.cross_entropy(lg.float().reshape(-1, 256), xb[:, 1:].reshape(-1), reduction="none").view(len(xb), -1)
        cw = target_weights(mb, 1.0)[:, :PREFIX - 1]
        img.append(ce[:, PREFIX - 1:].sum(1).double().cpu())
        cap.append((ce[:, :PREFIX - 1] * cw).sum(1).double().cpu()); nb.append(cw.sum(1).double().cpu())
    return torch.cat(img), torch.cat(cap), torch.cat(nb)


# ---------------------------------------------------------------- fast KV sampler (preallocated cache)
def _embed(model, idx, pos0):
    x = model.tok_emb(idx)
    if model.pos_type == "learned":
        x = x + model.pos_emb(torch.arange(pos0, pos0 + idx.shape[1], device=idx.device))[None]
    return x


def _block(blk, x, pos0, cache, i, total, cos, sin):
    a = blk.attn
    B, T, C = x.shape
    h = blk.n1(x)
    q, k, v = a.qkv(h).view(B, T, 3, a.nH, a.hd).permute(2, 0, 3, 1, 4)
    if a.use_rope:
        q = apply_rope(q, cos[pos0:pos0 + T], sin[pos0:pos0 + T]); k = apply_rope(k, cos[pos0:pos0 + T], sin[pos0:pos0 + T])
    if cache[i] is None:                                   # allocate lazily with the activation dtype (bf16 under autocast)
        cache[i] = (torch.empty(B, a.nH, total, a.hd, device=x.device, dtype=k.dtype),
                    torch.empty(B, a.nH, total, a.hd, device=x.device, dtype=v.dtype))
    K, V = cache[i]
    K[:, :, pos0:pos0 + T] = k; V[:, :, pos0:pos0 + T] = v
    if T > 1:
        assert pos0 == 0
        o = F.scaled_dot_product_attention(q, k, v, is_causal=True)
    else:
        o = F.scaled_dot_product_attention(q, K[:, :, :pos0 + 1], V[:, :, :pos0 + 1])
    x = x + a.proj(o.transpose(1, 2).reshape(B, T, C))
    return x + blk.ffn(blk.n2(x))


@torch.no_grad()
def sample_images(model, prefixes, cfg_w=1.0, temperature=1.0, generator=None, n=IMG_BYTES, null_prefix=None, progress=None,
                  shared_noise=False):
    """prefixes (B, PREFIX) long. Returns (B, n) long image bytes. cfg_w != 1 -> classifier-free guidance against
    the empty caption: logits = null + w * (cond - null). Static KV cache (no per-step concatenation).
    shared_noise=True: every row uses the SAME uniform draw per byte (inverse-CDF sampling), so prompts that differ by
    one word share their random numbers ("same seed, one word changed") - used for word-swap grids."""
    model.eval()
    dev = prefixes.device
    B = prefixes.shape[0]
    guided = cfg_w != 1.0
    if guided:
        if null_prefix is None:
            null_prefix = encode_captions([""], dev)[0]
        rows = torch.cat([prefixes, null_prefix.view(1, -1).expand(B, -1)])
    else:
        rows = prefixes
    R, P = rows.shape
    cache = [None] * len(model.blocks)
    cos, sin = getattr(model, "rope_cos", None), getattr(model, "rope_sin", None)

    def run(idx, pos0):
        x = _embed(model, idx, pos0)
        for i, blk in enumerate(model.blocks):
            x = _block(blk, x, pos0, cache, i, P + n, cos, sin)
        return model.lm_head(model.norm_f(x[:, -1:]))[:, 0].float()

    lg = run(rows, 0)
    out = torch.empty(B, n, dtype=torch.long, device=dev)
    for t in range(n):
        if guided:
            lg = lg[B:] + cfg_w * (lg[:B] - lg[B:])
        pr = F.softmax(lg / temperature, -1)
        if shared_noise:
            u = torch.rand(1, 1, device=dev, generator=generator)
            nxt = (pr.cumsum(-1) < u).sum(-1, keepdim=True).clamp_max(255)
        else:
            nxt = torch.multinomial(pr, 1, generator=generator)
        out[:, t] = nxt[:, 0]
        if progress and t % 2048 == 0:
            progress(t)
        if t == n - 1:
            break
        lg = run(torch.cat([nxt, nxt]) if guided else nxt, P + t)
    return out


def make_model(d_model, n_layers, n_heads, pos="learned"):
    """Plain GPTByte (vocab 256) sized for the 12,417-byte sequence. Learned absolute positions by default
    (what worked on CIFAR tonight); RoPE is a flag."""
    from gpt_byte import GPTByte, Config
    return GPTByte(Config(d_model=d_model, n_layers=n_layers, n_heads=n_heads, max_seq_len=SEQ, pos_type=pos,
                          tie_embeddings=False))


# 2026-10-08 floor fix: loss-upweight the floor "decision band" (image rows ROW0..ROW1-1) on floor-captioned samples
def parse_band(spec: str):
    """'36:40:10' -> (36, 40, 10.0). Empty -> None."""
    if not spec:
        return None
    r0, r1, k = spec.split(":")
    r0, r1, k = int(r0), int(r1), float(k)
    if not (0 <= r0 < r1 <= 64) or k <= 0:
        raise ValueError(f"bad --band-weight {spec!r}: need 0 <= ROW0 < ROW1 <= 64 and K > 0")
    return r0, r1, k


def apply_band_weight(w, caps, band, word="floor"):
    """w: (B, SEQ-1) target weights for x[:, 1:]; image byte j is target PREFIX-1+j; row r = bytes [r*192, (r+1)*192).
    Multiplies rows [r0, r1) by k, only for samples whose caption mentions `word`. Returns a new tensor."""
    if band is None:
        return w
    r0, r1, k = band
    has = torch.tensor([word in c.lower() for c in caps], dtype=torch.bool, device=w.device)
    if not bool(has.any()):
        return w
    w = w.clone()
    lo, hi = PREFIX - 1 + r0 * 192, PREFIX - 1 + r1 * 192
    w[has, lo:hi] *= k
    return w


# 2026-10-08 floor-first: image byte ORDER in the stream. "raster" = top row first (all runs so far). "bottom_up" = rows
# reversed (bottom row first, still left->right, RGB per pixel), so the floor - the bottom of every 3dshapes image - is the very
# first thing written after the caption. Everything outside the stream (judge, grids, npz, GIFs, data files) stays in natural
# top-down orientation: to_stream() on the way in (training batches, teacher-forced evals), from_stream() on the way out (samples).
ORDERS = ("raster", "bottom_up")


def _check_order(order):
    if order not in ORDERS:
        raise ValueError(f"unknown image order {order!r}; choose from {ORDERS}")


def to_stream(img, order):
    """Natural image bytes -> stream bytes. img: (..., 12288) or (..., 64, 64, 3), numpy or torch; returns (..., 12288) of the
    same type (always a fresh array/tensor for bottom_up). raster = identity (flattened). bottom_up is its own inverse."""
    _check_order(order)
    if tuple(img.shape[-3:]) == (RES, RES, 3):
        lead = tuple(img.shape[:-3])
    elif img.shape[-1] == IMG_BYTES:
        lead = tuple(img.shape[:-1])
    else:
        raise ValueError(f"bad image shape {tuple(img.shape)}")
    x = img.reshape(*lead, RES, RES, 3)
    if order == "bottom_up":
        x = x.flip(-3) if isinstance(img, torch.Tensor) else x[..., ::-1, :, :]
    return x.reshape(*lead, IMG_BYTES) if isinstance(img, torch.Tensor) else np.ascontiguousarray(x).reshape(*lead, IMG_BYTES)


def from_stream(x, order):
    """Stream bytes (..., 12288) -> natural image bytes (..., 12288). Inverse of to_stream."""
    return to_stream(x, order)          # both orders are involutions


def stream_pixel(order, p):
    """Stream pixel index p (0..4095) -> (row, col) in the natural image: where the p-th written pixel lands (for GIFs)."""
    _check_order(order)
    r, c = divmod(int(p), RES)
    return (RES - 1 - r, c) if order == "bottom_up" else (r, c)


# 2026-10-09 caption repeat: re-insert the WHOLE caption block (the same PREFIX bytes: NUL pad + caption + SEP) inside the one raw
# byte stream before every K-th image row (stream rows, i.e. after the order is applied), so the caption is never more than
# K*192 bytes behind the byte being written. Stream for K=8 (8 image chunks, 7 repeats):
#     [cap block][rows 0-7][cap block][rows 8-15] ... [cap block][rows 56-63]        13,320 bytes (vs 12,417)
# Fixed positions (left-padded blocks), so learned absolute positions and torch.compile shapes stay static.
# Repeated blocks are COPIES, never sampled: the sampler force-feeds each row's own block (the null row of classifier-free
# guidance gets the null block repeated, a dropped caption in training is empty in every block). Loss: image bytes (w=1) +
# optionally the FIRST caption block (w=caption_weight); repeated blocks are never targets. K=0 = the original layout exactly.
# 2026-10-09 thumbnail first: right after the caption block the model writes a T x T RGB THUMBNAIL of the picture (area mean of the
# 64x64 image, natural raster order, 3*T*T bytes; T=8 -> 192 bytes), then one force-fed separator byte (SEP), then the full 64x64
# image in the usual stream order. One raw byte stream, nothing image-specific in the model:
#     [cap block 129][thumb 192][SEP][image 12,288]                                           12,610 bytes (vs 12,417)
# Every caption word gets decided EARLY (inside the first 192 bytes after the caption), and the full image is then drawn with
# its own rough version in view. Thumbnail bytes are sampled + loss targets (w=thumb_weight); the separator is a force-fed constant
# (never sampled, never a target). T=0 = off. Caption repeat and thumbnail are mutually exclusive.
THUMB_SIZES = (0, 1, 2, 4, 8, 16, 32)


def thumbnail(img, T):
    """Area-mean downsample of NATURAL 64x64 RGB images: (..., 12288) or (..., 64, 64, 3) uint8/int, numpy or torch ->
    (..., T*T*3) of the same kind (uint8 numpy / long torch), raster order, round half up: (sum + n/2) // n."""
    if T not in THUMB_SIZES or T == 0:
        raise ValueError(f"thumbnail size {T}: need one of {THUMB_SIZES[1:]}")
    f = RES // T; n = f * f
    if tuple(img.shape[-3:]) == (RES, RES, 3):
        lead = tuple(img.shape[:-3])
    elif img.shape[-1] == IMG_BYTES:
        lead = tuple(img.shape[:-1])
    else:
        raise ValueError(f"bad image shape {tuple(img.shape)}")
    if isinstance(img, torch.Tensor):
        x = img.reshape(*lead, T, f, T, f, 3).long().sum((-4, -2))
        return ((x + n // 2) // n).reshape(*lead, T * T * 3)
    x = np.asarray(img).reshape(*lead, T, f, T, f, 3).astype(np.int64).sum((-4, -2))
    return ((x + n // 2) // n).astype(np.uint8).reshape(*lead, T * T * 3)


class Layout:
    def __init__(self, repeat_k: int = 0, thumb: int = 0):
        k = int(repeat_k or 0); T = int(thumb or 0)
        if k < 0 or (k and RES % k):
            raise ValueError(f"caption repeat K={k}: need 0 (off) or a divisor of 64 (1, 2, 4, 8, 16, 32, 64)")
        if T not in THUMB_SIZES:
            raise ValueError(f"thumbnail T={T}: need one of {THUMB_SIZES} (0 = off)")
        if k and T:
            raise ValueError("caption repeat and thumbnail-first are mutually exclusive")
        self.k, self.thumb = k, T
        self.thumb_bytes = 3 * T * T
        n_rep = 0 if k == 0 else RES // k - 1
        self.n_repeats = n_rep
        self.seq = PREFIX * (1 + n_rep) + (self.thumb_bytes + 1 if T else 0) + IMG_BYTES
        rows_per = RES if k == 0 else k
        img_pos, cap_starts, segs, p = [], [0], [("cap", 0, PREFIX)], PREFIX
        self.thumb_pos = np.zeros(0, dtype=np.int64); self.sep_pos = None
        if T:
            segs.append(("thumb", p, p + self.thumb_bytes)); self.thumb_pos = np.arange(p, p + self.thumb_bytes); p += self.thumb_bytes
            segs.append(("sep", p, p + 1)); self.sep_pos = p; p += 1
        for c in range(RES // rows_per):
            if c > 0:
                cap_starts.append(p); segs.append(("cap", p, p + PREFIX)); p += PREFIX
            n = rows_per * RES * 3
            img_pos.append(np.arange(p, p + n)); segs.append(("img", p, p + n)); p += n
        assert p == self.seq
        self.img_pos = np.concatenate(img_pos)               # x position of stream image byte j (len 12,288, increasing)
        self.cap_starts = cap_starts                          # x positions where a caption block starts (first = 0)
        self.segments = segs                                  # ordered ("cap"|"thumb"|"sep"|"img", start, end) covering 0..seq
        self._t = {}

    @property
    def plain(self):
        """True = the original 12,417-byte layout (old functions are used bit for bit)."""
        return self.k == 0 and self.thumb == 0

    def _pos_t(self, name, arr, dev):
        key = (name, str(dev))
        if key not in self._t:
            self._t[key] = torch.as_tensor(arr, dtype=torch.long, device=dev)
        return self._t[key]

    def _img_pos_t(self, dev):
        return self._pos_t("img", self.img_pos, dev)

    def build(self, prefix, img_stream, thumb=None):
        """prefix (B, PREFIX) long + stream-order image bytes (B, 12288) [+ thumbnail bytes (B, 3T^2) when T > 0] -> x (B, seq)."""
        if self.thumb:
            if thumb is None or tuple(thumb.shape) != (prefix.shape[0], self.thumb_bytes):
                raise ValueError(f"thumbnail layout needs thumb (B, {self.thumb_bytes}); got {None if thumb is None else tuple(thumb.shape)}")
            sep = torch.full((prefix.shape[0], 1), SEP, dtype=torch.long, device=prefix.device)
            return torch.cat([prefix, thumb.long(), sep, img_stream.long()], 1)
        if self.k == 0:
            return torch.cat([prefix, img_stream.long()], 1)
        B = prefix.shape[0]
        parts, j = [], 0
        for kind, s, e in self.segments:
            if kind == "cap":
                parts.append(prefix)
            else:
                parts.append(img_stream[:, j:j + (e - s)].long()); j += e - s
        x = torch.cat(parts, 1)
        assert x.shape == (B, self.seq)
        return x

    def image_of(self, x):
        """full x (B, seq) -> stream-order image bytes (B, 12288)."""
        return x[:, self._img_pos_t(x.device)]

    def thumb_of(self, x):
        """full x (B, seq) -> thumbnail bytes (B, 3T^2) (empty when T = 0)."""
        return x[:, self._pos_t("thumb", self.thumb_pos, x.device)]

    def image_targets(self, dev="cpu"):
        """indices into the target axis (x[:, 1:]) of the 12,288 image bytes."""
        return self._img_pos_t(dev) - 1

    def thumb_targets(self, dev="cpu"):
        """indices into the target axis (x[:, 1:]) of the thumbnail bytes (empty when T = 0)."""
        return self._pos_t("thumb", self.thumb_pos, dev) - 1

    def target_weights(self, cap_mask, caption_weight=1.0, thumb_weight=1.0):
        """(B, seq-1) weights for x[:, 1:]: first caption block bytes + SEP = caption_weight, thumbnail bytes = thumb_weight,
        image bytes = 1, rest (pads, repeated blocks, the thumbnail separator) 0."""
        B = cap_mask.shape[0]
        w = torch.zeros(B, self.seq, device=cap_mask.device)
        w[:, :CAP_MAX] = cap_mask[:, :CAP_MAX].float() * caption_weight
        w[:, CAP_MAX] = caption_weight
        if self.thumb:
            w[:, self._pos_t("thumb", self.thumb_pos, cap_mask.device)] = thumb_weight
        w[:, self._img_pos_t(cap_mask.device)] = 1.0
        return w[:, 1:]


def layout_of(settings) -> "Layout":
    """Layout from a trainer settings dict / argparse namespace (old runs have no caption_repeat / thumb -> 0)."""
    s = settings if isinstance(settings, dict) else vars(settings)
    return Layout(s.get("caption_repeat", 0) or 0, s.get("thumb", 0) or 0)


def joint_loss_l(logits, x, wts, layout: Layout):
    """Layout-aware joint_loss: (weighted mean CE, image CE nats/byte, first-caption CE nats/byte). Thumbnail CE is in the
    weighted loss but not in the image number (see eval_nll_parts for it)."""
    if layout.plain:
        return joint_loss(logits, x, wts)
    ce = F.cross_entropy(logits.float().reshape(-1, 256), x[:, 1:].reshape(-1), reduction="none").view(x.shape[0], -1)
    loss = (ce * wts).sum() / wts.sum().clamp_min(1)
    img = ce[:, layout.image_targets(x.device)].mean()
    capw = (wts[:, :PREFIX - 1] > 0).float()
    cap = (ce[:, :PREFIX - 1] * capw).sum() / capw.sum().clamp_min(1)
    return loss, img.detach(), cap.detach()


@torch.no_grad()
def eval_nll_l(model, x, cap_mask, layout: Layout, bs=16):
    """Layout-aware eval_nll: image nats = the 12,288 image bytes only (repeated caption blocks / thumbnail are not in it)."""
    if layout.plain:
        return eval_nll(model, x, cap_mask, bs)
    img, _, cap, nb = eval_nll_parts(model, x, cap_mask, layout, bs)
    return img, cap, nb


@torch.no_grad()
def eval_nll_parts(model, x, cap_mask, layout: Layout, bs=16):
    """(image nats (N,), thumbnail nats (N,) [zeros when T = 0], caption nats (N,), caption bytes (N,)) on CPU."""
    img, th, cap, nb = [], [], [], []
    for b in range(0, len(x), bs):
        xb, mb = x[b:b + bs], cap_mask[b:b + bs]
        lg, _, _ = model(xb[:, :-1])
        ce = F.cross_entropy(lg.float().reshape(-1, 256), xb[:, 1:].reshape(-1), reduction="none").view(len(xb), -1)
        cw = target_weights(mb, 1.0)[:, :PREFIX - 1]
        img.append(ce[:, layout.image_targets(xb.device)].sum(1).double().cpu())
        th.append(ce[:, layout.thumb_targets(xb.device)].sum(1).double().cpu())
        cap.append((ce[:, :PREFIX - 1] * cw).sum(1).double().cpu()); nb.append(cw.sum(1).double().cpu())
    return torch.cat(img), torch.cat(th), torch.cat(cap), torch.cat(nb)


def _block_chunk(blk, x, pos0, cache, i, total, cos, sin):
    """Like _block, but T >= 1 new tokens at pos0 > 0 attending to the cached prefix (used to force-feed a caption block)."""
    a = blk.attn
    B, T, C = x.shape
    h = blk.n1(x)
    q, k, v = a.qkv(h).view(B, T, 3, a.nH, a.hd).permute(2, 0, 3, 1, 4)
    if a.use_rope:
        q = apply_rope(q, cos[pos0:pos0 + T], sin[pos0:pos0 + T]); k = apply_rope(k, cos[pos0:pos0 + T], sin[pos0:pos0 + T])
    K, V = cache[i]
    K[:, :, pos0:pos0 + T] = k; V[:, :, pos0:pos0 + T] = v
    qi = torch.arange(pos0, pos0 + T, device=x.device)[:, None]
    kj = torch.arange(pos0 + T, device=x.device)[None, :]
    o = F.scaled_dot_product_attention(q, K[:, :, :pos0 + T], V[:, :, :pos0 + T], attn_mask=kj <= qi)
    x = x + a.proj(o.transpose(1, 2).reshape(B, T, C))
    return x + blk.ffn(blk.n2(x))


@torch.no_grad()
def sample_images_l(model, prefixes, layout: Layout, cfg_w=1.0, temperature=1.0, generator=None, n=IMG_BYTES, null_prefix=None,
                    progress=None, shared_noise=False, return_thumb=False):
    """Layout-aware sample_images: returns (B, n) STREAM-order image bytes [and (B, 3T^2) thumbnail bytes if return_thumb].
    Plain layout -> exactly sample_images. With repeats, every caption block is force-fed (cond rows: their own caption; guidance
    null rows: the null caption), one chunked forward per block. Thumbnail-first: the 3T^2 thumbnail bytes are SAMPLED (guided like
    image bytes; the guidance null row = null caption + the same sampled thumbnail), then the separator is force-fed, then the image.
    Exactly one random draw per sampled byte, in stream order (shared_noise keeps "same seed, one word changed")."""
    if layout.plain:
        out = sample_images(model, prefixes, cfg_w=cfg_w, temperature=temperature, generator=generator, n=n,
                            null_prefix=null_prefix, progress=progress, shared_noise=shared_noise)
        return (out, out[:, :0]) if return_thumb else out
    model.eval()
    dev = prefixes.device
    B = prefixes.shape[0]
    guided = cfg_w != 1.0
    if guided:
        if null_prefix is None:
            null_prefix = encode_captions([""], dev)[0]
        rows = torch.cat([prefixes, null_prefix.view(1, -1).expand(B, -1)])
    else:
        rows = prefixes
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

    lg = run(rows, 0)                                       # first caption block (segment 0)
    out = torch.empty(B, n, dtype=torch.long, device=dev)
    th = torch.empty(B, layout.thumb_bytes, dtype=torch.long, device=dev)
    t = 0                                                   # image bytes sampled so far
    for kind, s, e in layout.segments[1:]:
        if t >= n:
            break
        if kind == "cap":
            lg = run(rows, s)                               # force-feed this row's own block (cond or null)
            continue
        if kind == "sep":                                   # force-feed the constant separator (every row)
            lg = run(torch.full((rows.shape[0], 1), SEP, dtype=torch.long, device=dev), s)
            continue
        for p in range(s, e):
            if guided:
                lg = lg[B:] + cfg_w * (lg[:B] - lg[B:])
            pr = F.softmax(lg / temperature, -1)
            if shared_noise:
                u = torch.rand(1, 1, device=dev, generator=generator)
                nxt = (pr.cumsum(-1) < u).sum(-1, keepdim=True).clamp_max(255)
            else:
                nxt = torch.multinomial(pr, 1, generator=generator)
            if kind == "thumb":
                th[:, p - s] = nxt[:, 0]
            else:
                out[:, t] = nxt[:, 0]
                if progress and t % 2048 == 0:
                    progress(t)
                t += 1
                if t >= n or p == total - 1:
                    break
            if p + 1 < e:                                   # next position is sampled in this segment: feed the sample
                lg = run(torch.cat([nxt, nxt]) if guided else nxt, p)
            else:                                           # next position starts a forced segment: feed the sample, discard lg
                run(torch.cat([nxt, nxt]) if guided else nxt, p)
    return (out, th) if return_thumb else out


def make_model_l(d_model, n_layers, n_heads, pos="learned", layout: Layout | None = None):
    """make_model with max_seq_len = the layout's sequence length (plain layout -> SEQ, identical to make_model)."""
    from gpt_byte import GPTByte, Config
    seq = SEQ if layout is None else layout.seq
    return GPTByte(Config(d_model=d_model, n_layers=n_layers, n_heads=n_heads, max_seq_len=seq, pos_type=pos, tie_embeddings=False))
