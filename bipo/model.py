"""BIPO-1B: one decoder-only transformer over raw bytes.

Every training example is a single 12,610-byte stream::

    caption (128 bytes, UTF-8, left-padded with NUL) | "\\n" | 8x8 RGB thumbnail (192 bytes) | "\\n" | 64x64 RGB image (12,288 bytes)

Every value is a byte (0..255). Tokenizer-free in the sense of MegaByte and BLT: no learned tokenizer or codebook, no text encoder, no VAE, no diffusion, and no outside pretrained weights. Inputs and outputs are raw bytes, and the global model groups image bytes into fixed 4x4 patches.

Architecture (``arch = "hybblk"``):

* a global causal transformer over 578 positions: one per "front" byte (caption + SEP + thumbnail + SEP = 322 bytes),
  then one per 4x4-pixel image block (48 bytes, 256 blocks);
* a small causal local decoder that writes the 48 bytes of each block, conditioned on that block's global output.

Image bytes are modelled in 4x4-block order; :func:`generate` returns ordinary raster-order images. Parameter names
match the research code in ``training/`` so the released state dict loads with ``strict=True``
(``tests/test_parity.py`` checks that this file and the training code give the same logits, to 1e-5, and identical samples).
"""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Optional, Sequence, Tuple, Union

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

PAD, SEP = 0x00, 0x0A
CAP_MAX = 128                 # caption slot, bytes
PREFIX = CAP_MAX + 1          # caption slot + SEP
THUMB = 8 * 8 * 3             # 8x8 RGB thumbnail, 192 bytes
NF = PREFIX + THUMB + 1       # 322 "front" bytes (caption + SEP + thumbnail + SEP)
RES, BS = 64, 4               # image side, block side
NB = RES // BS                # 16 blocks per side
IMG = RES * RES * 3           # 12,288 image bytes
SEQ = NF + IMG                # 12,610 bytes per stream


@dataclass
class Config:
    d_model: int
    n_layers: int
    n_heads: int
    ffn_mult: float = 2.6667


class RMSNorm(nn.Module):
    def __init__(self, d: int, eps: float = 1e-6):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(d))
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        norm = x.float().pow(2).mean(-1, keepdim=True).add(self.eps).rsqrt()
        return (x.float() * norm).type_as(x) * self.weight


class Attention(nn.Module):
    def __init__(self, c: Config):
        super().__init__()
        self.nH, self.hd = c.n_heads, c.d_model // c.n_heads
        self.qkv = nn.Linear(c.d_model, 3 * c.d_model, bias=False)
        self.proj = nn.Linear(c.d_model, c.d_model, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, T, C = x.shape
        q, k, v = self.qkv(x).view(B, T, 3, self.nH, self.hd).permute(2, 0, 3, 1, 4)
        o = F.scaled_dot_product_attention(q, k, v, is_causal=T > 1)
        return self.proj(o.transpose(1, 2).reshape(B, T, C))


class FFN(nn.Module):
    """SwiGLU feed-forward, hidden size rounded up to a multiple of 64."""

    def __init__(self, c: Config):
        super().__init__()
        h = ((int(c.d_model * c.ffn_mult) + 63) // 64) * 64
        self.gate = nn.Linear(c.d_model, h, bias=False)
        self.up = nn.Linear(c.d_model, h, bias=False)
        self.down = nn.Linear(h, c.d_model, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.down(F.silu(self.gate(x)) * self.up(x))


class Block(nn.Module):
    """Pre-norm transformer block: x + attn(norm(x)), then x + ffn(norm(x))."""

    def __init__(self, c: Config):
        super().__init__()
        self.n1, self.attn = RMSNorm(c.d_model), Attention(c)
        self.n2, self.ffn = RMSNorm(c.d_model), FFN(c)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.attn(self.n1(x))
        return x + self.ffn(self.n2(x))


def block_perm() -> torch.Tensor:
    """``perm[j]`` = raster index of the j-th image byte in 4x4-block order."""
    by, bx, py, px, c = torch.meshgrid(torch.arange(NB), torch.arange(NB), torch.arange(BS), torch.arange(BS),
                                       torch.arange(3), indexing="ij")
    return (((by * BS + py) * RES + (bx * BS + px)) * 3 + c).reshape(-1)


class ByteModel(nn.Module):
    """The 1B model. Defaults are the released configuration (969,833,952 parameters)."""

    def __init__(self, d_global: int = 2016, n_global: int = 19, h_global: int = 21,
                 d_local: int = 384, n_local: int = 2, h_local: int = 6, patch: int = 48):
        super().__init__()
        assert patch == BS * BS * 3 and d_global % patch == 0
        self.P = patch                      # bytes per image block
        self.e_g = d_global // patch        # per-byte embedding width inside a block
        self.NP = IMG // patch              # 256 image blocks
        self.NG = NF + self.NP              # 578 global positions
        self.g_emb = nn.Embedding(256, self.e_g)
        self.g_pos = nn.Embedding(self.NG, d_global)
        self.f_emb = nn.Embedding(256, d_global)
        self.f_head = nn.Linear(d_global, 256, bias=False)
        self.g_blocks = nn.ModuleList([Block(Config(d_global, n_global, h_global)) for _ in range(n_global)])
        self.g_norm = RMSNorm(d_global)
        self.g2l = nn.Linear(d_global, patch * d_local, bias=False)
        self.l_emb = nn.Embedding(256, d_local)
        self.l_start = nn.Parameter(torch.zeros(d_local))   # unused by this model; kept so the state dict loads strictly
        self.l_blocks = nn.ModuleList([Block(Config(d_local, n_local, h_local)) for _ in range(n_local)])
        self.l_norm = RMSNorm(d_local)
        self.lm_head = nn.Linear(d_local, 256, bias=False)
        p = block_perm()
        self.register_buffer("perm", p, persistent=False)
        self.register_buffer("inv", torch.argsort(p), persistent=False)

    def forward(self, idx: torch.Tensor) -> torch.Tensor:
        """Teacher-forced logits (for likelihood / bits-per-byte).

        Args:
            idx: ``(B, SEQ - 1)`` long tensor, a raster-order stream without its last byte.
        Returns:
            ``(B, SEQ - 1, 256)`` logits for bytes ``1..SEQ-1`` in raster order.
        """
        B, T = idx.shape
        assert T == SEQ - 1
        u = F.pad(idx, (0, 1))
        u = torch.cat([u[:, :NF], u[:, NF:][:, self.perm]], 1)
        P, n = self.P, self.NP
        xf = self.f_emb(u[:, :NF]) + self.g_pos.weight[:NF][None]
        e = self.g_emb(u[:, NF - P:NF + (n - 1) * P]).view(B, n, P * self.e_g)
        g = torch.cat([xf.to(e.dtype), e + self.g_pos.weight[NF:NF + n][None].to(e.dtype)], 1)
        for b in self.g_blocks:
            g = b(g)
        g = self.g_norm(g)
        lf = self.f_head(g[:, :NF - 1])
        h = self.g2l(g[:, NF:]).reshape(B * n, P, -1)
        up = u[:, NF:].reshape(B * n, P)
        prev = u[:, NF - 1:NF - 1 + n * P].view(B, n, P)[:, :, 0].reshape(-1)
        x = torch.cat([self.l_emb(prev)[:, None], self.l_emb(up[:, :-1])], 1) + h
        for b in self.l_blocks:
            x = b(x)
        lp = self.lm_head(self.l_norm(x)).view(B, n * P, 256)
        return torch.cat([lf.to(lp.dtype), lp[:, self.inv]], 1)


def encode_captions(captions: Sequence[str], device: Union[str, torch.device] = "cpu") -> torch.Tensor:
    """Captions -> ``(B, 129)`` long tensor: UTF-8 bytes left-padded with NUL to 128, then SEP.

    Raises ValueError for captions over 128 bytes or containing NUL / newline.
    """
    rows = []
    for c in captions:
        b = c.encode("utf-8")
        if len(b) > CAP_MAX:
            raise ValueError(f"caption is {len(b)} bytes; the model reads at most {CAP_MAX}: {c!r}")
        if PAD in b or SEP in b:
            raise ValueError(f"caption may not contain NUL or newline: {c!r}")
        rows.append(list(bytes([PAD]) * (CAP_MAX - len(b)) + b + bytes([SEP])))
    return torch.tensor(rows, dtype=torch.long, device=device)


@torch.no_grad()
def _cached_block(blk: Block, x: torch.Tensor, caches: list, i: int):
    """One transformer block on new positions ``x`` (R, n, C) with a KV cache; returns (output, new cache)."""
    a = blk.attn
    R, n, C = x.shape
    q, k, v = a.qkv(blk.n1(x)).view(R, n, 3, a.nH, a.hd).permute(2, 0, 3, 1, 4)
    if caches[i] is not None:
        k = torch.cat([caches[i][0], k], 2)
        v = torch.cat([caches[i][1], v], 2)
    L = k.shape[2]
    mask = torch.arange(L, device=x.device)[None] <= torch.arange(L - n, L, device=x.device)[:, None]
    o = F.scaled_dot_product_attention(q, k, v, attn_mask=mask)
    x = x + a.proj(o.transpose(1, 2).reshape(R, n, C))
    return x + blk.ffn(blk.n2(x)), (k, v)


@torch.no_grad()
def generate(model: ByteModel, captions: Sequence[str], cfg: float = 3.0, seed: Optional[int] = None,
             generator: Optional[torch.Generator] = None,
             progress: Optional[Callable[[int, int], None]] = None) -> Tuple[np.ndarray, np.ndarray]:
    """Sample one image per caption.

    The model first writes an 8x8 colour thumbnail, then the 64x64 image block by block. Sampling is plain
    multinomial at temperature 1 (no top-k / top-p), with classifier-free guidance against the empty caption.

    Args:
        model: a loaded :class:`ByteModel`.
        captions: up to 128 UTF-8 bytes each, no newlines.
        cfg: guidance weight. 1.0 = off; 3.0 (more natural) and 6.0 (follows the caption harder) were evaluated.
        seed: seed for a fresh ``torch.Generator`` on the model's device (ignored if ``generator`` is given).
        generator: an explicit ``torch.Generator``; it must live on the model's device.
        progress: optional callback ``progress(blocks_done, blocks_total)``.

    The whole batch shares one random stream, so an image depends on its seed *and* on the other captions in the batch
    (and on device / dtype). Generate a caption alone to get a result that depends only on (caption, seed).
    Returns:
        ``(images, thumbnails)``: uint8 arrays of shape ``(B, 64, 64, 3)`` and ``(B, 8, 8, 3)``.
    """
    model.eval()
    dev = next(model.parameters()).device
    if generator is None and seed is not None:
        generator = torch.Generator(device=dev).manual_seed(int(seed))
    B = len(captions)
    pre = encode_captions(captions, dev)
    guided = cfg != 1.0
    rows = torch.cat([pre, encode_captions([""], dev).expand(B, -1)]) if guided else pre
    R, P = rows.shape[0], model.P
    u = torch.zeros(R, SEQ, dtype=torch.long, device=dev)
    u[:, :PREFIX] = rows
    caches = [None] * len(model.g_blocks)
    th = torch.empty(B, THUMB, dtype=torch.long, device=dev)

    def pick(logits):
        return torch.multinomial(F.softmax(logits, -1), 1, generator=generator)

    def feed(x):
        for i, b in enumerate(model.g_blocks):
            x, caches[i] = _cached_block(b, x, caches, i)
        return model.g_norm(x)

    def put(pos, nxt):   # the conditional and unconditional rows share every sampled byte
        u[:, pos] = torch.cat([nxt, nxt])[:, 0] if guided else nxt[:, 0]

    def mix(logits):
        logits = logits.float()
        return logits[B:] + cfg * (logits[:B] - logits[B:]) if guided else logits

    # 1) thumbnail, one global position per byte
    p = PREFIX
    h = feed(model.f_emb(u[:, :p]) + model.g_pos.weight[:p][None])[:, -1]
    while p < NF:
        if p == NF - 1:
            u[:, p] = SEP
        else:
            nxt = pick(mix(model.f_head(h)))
            put(p, nxt)
            th[:, p - PREFIX] = nxt[:, 0]
        h = feed(model.f_emb(u[:, p:p + 1]) + model.g_pos.weight[p:p + 1][None])[:, -1]
        p += 1
    # 2) image, one global position per 4x4 block, 48 local steps per block
    for k in range(model.NP):
        s = NF + k * P
        e = model.g_emb(u[:, s - P:s]).reshape(R, 1, -1) + model.g_pos.weight[NF + k][None, None]
        hk = model.g2l(feed(e)).view(R, P, -1)
        lc = [None] * len(model.l_blocks)
        for i in range(P):
            x = model.l_emb(u[:, s + i - 1])[:, None] + hk[:, i:i + 1]
            for j, b in enumerate(model.l_blocks):
                x, lc[j] = _cached_block(b, x, lc, j)
            put(s + i, pick(mix(model.lm_head(model.l_norm(x))[:, -1])))
        if progress:
            progress(k + 1, model.NP)
    img = u[:B, NF:][:, model.inv]
    return (img.view(B, RES, RES, 3).to(torch.uint8).cpu().numpy(),
            th.view(B, 8, 8, 3).to(torch.uint8).cpu().numpy())


def load(path: Union[str, Path], device: Union[str, torch.device] = "cpu",
         dtype: torch.dtype = torch.float32) -> ByteModel:
    """Load released weights: a ``*.safetensors`` file with ``config.json`` in the same directory.

    Floating-point tensors are cast to ``dtype`` (the file stores bfloat16; ``torch.bfloat16`` halves memory and is
    faster on GPUs that support it, ``torch.float32`` works everywhere).
    """
    from safetensors.torch import load_file
    path = Path(path)
    if path.suffix != ".safetensors":
        raise ValueError(f"expected a .safetensors file, got {path}")
    sd = load_file(str(path))
    mb = json.loads((path.parent / "config.json").read_text())["mb"]
    m = ByteModel(**mb)
    m.load_state_dict({k: v.to(dtype) if v.is_floating_point() else v for k, v in sd.items()}, strict=True)
    return m.to(device).eval()
