#!/usr/bin/env python3
"""GPTByte: a clean decoder-only transformer over raw bytes.

Purity: vocab is the 256 byte values, no learned tokenizer or codebook, no modality tokens, no
per-modality machinery. Position handling is the only arm we vary:
  pos_type="rope"     -> rotary embeddings (main arm)
  pos_type="learned"  -> learned absolute positions (side arm, iGPT-style)
Both are generic 1D sequence positions, thesis-consistent.

Attention uses F.scaled_dot_product_attention (flash/memory-efficient on GPU,
math fallback on CPU). Generation uses a KV cache for speed.
"""
from __future__ import annotations
import math
from dataclasses import dataclass
import torch
import torch.nn as nn
import torch.nn.functional as F
import os as _os

# 2026-11-28 (first 8x B300 run): torch 2.11+cu128 has no sm_103 cuDNN SDPA plan ("No valid execution plans built"), and torch's default
# backend order tries cuDNN first, so every trainer that never calls set_sdpa (S1 train_thumbdiag) died at the first attention call.
# run_bigrun.sh exports BYTE_NO_CUDNN_SDPA=1 when sdpa_probe.py says cuDNN fails; every importer of this module then uses flash/efficient/math.
if _os.environ.get("BYTE_NO_CUDNN_SDPA") == "1" and torch.cuda.is_available():
    torch.backends.cuda.enable_cudnn_sdp(False)


@dataclass
class Config:
    vocab_size: int = 256
    d_model: int = 1024
    n_layers: int = 24
    n_heads: int = 16
    max_seq_len: int = 16384
    pos_type: str = "rope"        # "rope" | "learned"
    rope_base: float = 10000.0
    ffn_mult: float = 2.6667      # SwiGLU; ~matches a 4x MLP in param count
    dropout: float = 0.0
    tie_embeddings: bool = True

    @staticmethod
    def small():                  # CPU sanity config
        return Config(d_model=128, n_layers=2, n_heads=4, max_seq_len=512)

    @staticmethod
    def m300():                   # ~300M primary run
        return Config(d_model=1024, n_layers=24, n_heads=16, max_seq_len=16384)


class RMSNorm(nn.Module):
    def __init__(self, d, eps=1e-6):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(d))
        self.eps = eps

    def forward(self, x):
        norm = x.float().pow(2).mean(-1, keepdim=True).add(self.eps).rsqrt()
        return (x.float() * norm).type_as(x) * self.weight


def build_rope_cache(max_len, head_dim, base, dtype=torch.float32):
    half = head_dim // 2
    theta = 1.0 / (base ** (torch.arange(0, half, dtype=dtype) / half))
    pos = torch.arange(max_len, dtype=dtype)
    freqs = torch.outer(pos, theta)          # (max_len, half)
    return freqs.cos(), freqs.sin()


def apply_rope(x, cos, sin):
    # x: (B, nH, T, hd); cos/sin: (T, hd/2)
    hd = x.shape[-1]
    x1, x2 = x[..., :hd // 2], x[..., hd // 2:]
    cos = cos[None, None, :, :].to(x.dtype)
    sin = sin[None, None, :, :].to(x.dtype)
    return torch.cat([x1 * cos - x2 * sin, x2 * cos + x1 * sin], dim=-1)


class Attention(nn.Module):
    def __init__(self, cfg: Config):
        super().__init__()
        assert cfg.d_model % cfg.n_heads == 0
        self.nH = cfg.n_heads
        self.hd = cfg.d_model // cfg.n_heads
        self.qkv = nn.Linear(cfg.d_model, 3 * cfg.d_model, bias=False)
        self.proj = nn.Linear(cfg.d_model, cfg.d_model, bias=False)
        self.use_rope = (cfg.pos_type == "rope")
        self.drop = cfg.dropout

    def forward(self, x, cos, sin, cache=None, pos_offset=0):
        B, T, C = x.shape
        qkv = self.qkv(x).view(B, T, 3, self.nH, self.hd).permute(2, 0, 3, 1, 4)
        q, k, v = qkv[0], qkv[1], qkv[2]      # each (B, nH, T, hd)
        if self.use_rope:
            c = cos[pos_offset:pos_offset + T]
            s = sin[pos_offset:pos_offset + T]
            q = apply_rope(q, c, s)
            k = apply_rope(k, c, s)
        if cache is not None:
            pk, pv = cache
            k = torch.cat([pk, k], dim=2)
            v = torch.cat([pv, v], dim=2)
        new_cache = (k, v)
        causal_mask = None
        is_causal = T > 1
        if cache is not None and T > 1:
            # Cached chunks need a causal diagonal offset by the prefix length.
            queries = torch.arange(T, device=x.device) + cache[0].shape[2]
            keys = torch.arange(k.shape[2], device=x.device)
            causal_mask = keys[None, :] <= queries[:, None]
            is_causal = False
        out = F.scaled_dot_product_attention(
            q, k, v, attn_mask=causal_mask, is_causal=is_causal,
            dropout_p=self.drop if self.training else 0.0)
        out = out.transpose(1, 2).contiguous().view(B, T, C)
        return self.proj(out), new_cache


class FFN(nn.Module):
    def __init__(self, cfg: Config):
        super().__init__()
        h = int(cfg.d_model * cfg.ffn_mult)
        h = ((h + 63) // 64) * 64
        self.gate = nn.Linear(cfg.d_model, h, bias=False)
        self.up = nn.Linear(cfg.d_model, h, bias=False)
        self.down = nn.Linear(h, cfg.d_model, bias=False)

    def forward(self, x):
        return self.down(F.silu(self.gate(x)) * self.up(x))


class Block(nn.Module):
    def __init__(self, cfg: Config):
        super().__init__()
        self.n1 = RMSNorm(cfg.d_model)
        self.attn = Attention(cfg)
        self.n2 = RMSNorm(cfg.d_model)
        self.ffn = FFN(cfg)

    def forward(self, x, cos, sin, cache=None, pos_offset=0):
        h, nc = self.attn(self.n1(x), cos, sin, cache, pos_offset)
        x = x + h
        x = x + self.ffn(self.n2(x))
        return x, nc


class GPTByte(nn.Module):
    def __init__(self, cfg: Config):
        super().__init__()
        if cfg.vocab_size != 256:
            raise ValueError("vocab_size must be 256 for raw bytes")
        if cfg.pos_type not in ("learned", "rope"):
            raise ValueError("pos_type must be learned or rope")
        self.cfg = cfg
        self.tok_emb = nn.Embedding(cfg.vocab_size, cfg.d_model)
        self.pos_type = cfg.pos_type
        if cfg.pos_type == "learned":
            self.pos_emb = nn.Embedding(cfg.max_seq_len, cfg.d_model)
        self.blocks = nn.ModuleList([Block(cfg) for _ in range(cfg.n_layers)])
        self.norm_f = RMSNorm(cfg.d_model)
        self.lm_head = nn.Linear(cfg.d_model, cfg.vocab_size, bias=False)
        if cfg.tie_embeddings:
            self.lm_head.weight = self.tok_emb.weight
        if cfg.pos_type == "rope":
            cos, sin = build_rope_cache(cfg.max_seq_len, cfg.d_model // cfg.n_heads, cfg.rope_base)
            self.register_buffer("rope_cos", cos, persistent=False)
            self.register_buffer("rope_sin", sin, persistent=False)
        self.apply(self._init_weights)

    def _init_weights(self, m):
        if isinstance(m, nn.Linear):
            nn.init.normal_(m.weight, mean=0.0, std=0.02)
            if m.bias is not None:
                nn.init.zeros_(m.bias)
        elif isinstance(m, nn.Embedding):
            nn.init.normal_(m.weight, mean=0.0, std=0.02)

    def n_params(self, non_embedding=True):
        n = sum(p.numel() for p in self.parameters())
        if non_embedding and self.pos_type == "learned":
            n -= self.pos_emb.weight.numel()
        return n

    def forward(self, idx, targets=None, caches=None, use_cache=False, pos_offset=None):
        B, T = idx.shape
        prefix_len = 0
        if caches is not None:
            if len(caches) != len(self.blocks):
                raise ValueError("caches must contain one key/value pair per layer")
            for i, cache in enumerate(caches):
                if not isinstance(cache, (tuple, list)) or len(cache) != 2:
                    raise ValueError("each cache must be a key/value pair")
                k, v = cache
                attn = self.blocks[i].attn
                if any(not isinstance(t, torch.Tensor) or t.ndim != 4
                       or (t.shape[0], t.shape[1], t.shape[3]) != (B, attn.nH, attn.hd)
                       for t in (k, v)):
                    raise ValueError("cache shape must be (batch, heads, prefix, head_dim)")
                if i == 0:
                    prefix_len = k.shape[2]
                if k.shape[2] != prefix_len or v.shape[2] != prefix_len:
                    raise ValueError("cache prefix lengths must match across all keys and values")
        if pos_offset is None:
            pos_offset = prefix_len
        elif caches is not None and pos_offset != prefix_len:
            raise ValueError("pos_offset must match cache prefix length")
        x = self.tok_emb(idx)
        if self.pos_type == "learned":
            pos = torch.arange(pos_offset, pos_offset + T, device=idx.device)
            x = x + self.pos_emb(pos)[None]
        cos = getattr(self, "rope_cos", None)
        sin = getattr(self, "rope_sin", None)
        new_caches = []
        for i, blk in enumerate(self.blocks):
            c = caches[i] if caches is not None else None
            x, nc = blk(x, cos, sin, c, pos_offset)
            new_caches.append(nc)
        x = self.norm_f(x)
        logits = self.lm_head(x)
        loss = None
        if targets is not None:
            loss = F.cross_entropy(logits.reshape(-1, logits.size(-1)), targets.reshape(-1))
        return logits, loss, (new_caches if use_cache else None)

    @torch.no_grad()
    def generate(self, idx, max_new_tokens, temperature=1.0, top_k=None, eos_byte=None):
        """Batched, KV-cached generation. idx: (B, T0) byte ids. Returns (B, T0+...)."""
        self.eval()
        B, T = idx.shape
        logits, _, caches = self.forward(idx, use_cache=True, caches=None, pos_offset=0)
        next_pos = T
        out = idx
        finished = torch.zeros(B, dtype=torch.bool, device=idx.device) if eos_byte is not None else None
        for _ in range(max_new_tokens):
            lg = logits[:, -1, :] / max(temperature, 1e-6)
            if top_k:
                v, _ = torch.topk(lg, min(top_k, lg.size(-1)))
                lg[lg < v[:, [-1]]] = -float("inf")
            probs = F.softmax(lg, dim=-1)
            nxt = torch.multinomial(probs, num_samples=1)
            if eos_byte is not None:
                nxt = nxt.masked_fill(finished[:, None], eos_byte)
                finished |= nxt[:, 0] == eos_byte
            out = torch.cat([out, nxt], dim=1)
            logits, _, caches = self.forward(nxt, use_cache=True, caches=caches, pos_offset=next_pos)
            next_pos += 1
            if eos_byte is not None and bool(finished.all()):
                break
        return out
