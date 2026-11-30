#!/usr/bin/env python3
"""2026-11-14: does the cudnn SDPA backend run OUR attention calls on this GPU + torch? Prints "cudnn" or "auto" as the last line.
Runs, under bf16 autocast with ONLY cudnn enabled (= train --sdpa cudnn): the hnet WinBlock call (5-D q, bool attn_mask (nb, W, 2W)),
the global causal call (is_causal=True), forward + backward. Any exception -> "auto" (the exception goes to stderr).
On B200 + torch 2.11 the masked call raises "RuntimeError: Invalid backend" (first cloud test), which used to cost a full smoke."""
import sys
import torch
import torch.nn.functional as F


def main():
    if not torch.cuda.is_available():
        print("auto"); return
    b = torch.backends.cuda
    b.enable_flash_sdp(False); b.enable_mem_efficient_sdp(False); b.enable_math_sdp(False); b.enable_cudnn_sdp(True)
    dev = "cuda"; W, nb, h, hd = 64, 4, 8, 64
    try:
        with torch.autocast("cuda", dtype=torch.bfloat16):
            q = torch.randn(2, h, nb, W, hd, device=dev, requires_grad=True)
            kv = torch.randn(2, h, nb, 2 * W, hd, device=dev, requires_grad=True)
            qi = torch.arange(W, device=dev)[:, None] + W; kj = torch.arange(2 * W, device=dev)[None]
            m = ((kj <= qi) & (kj > qi - W))[None].expand(nb, -1, -1).clone(); m[0, :, :W] = False
            o = F.scaled_dot_product_attention(q, kv, kv, attn_mask=m)
            g = torch.randn(2, 24, 256, 64, device=dev, requires_grad=True)
            o2 = F.scaled_dot_product_attention(g, g, g, is_causal=True)
        (o.float().sum() + o2.float().sum()).backward(); torch.cuda.synchronize()
        print(f"SDPA_PROBE cudnn ok on {torch.cuda.get_device_name()} torch {torch.__version__}", file=sys.stderr)
        print("cudnn")
    except Exception as exc:
        print(f"SDPA_PROBE cudnn FAIL on {torch.cuda.get_device_name()} torch {torch.__version__}: {type(exc).__name__}: {str(exc)[:200]}", file=sys.stderr)
        print("auto")


if __name__ == "__main__":
    main()
