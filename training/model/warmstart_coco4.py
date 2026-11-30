#!/usr/bin/env python3
"""Pilot 4 warm start: caption->thumbnail diagnostic weights (td-34m EMA, 321 learned positions) + pilot-3 50% EMA positions for
the image slots (321..12609). Everything except pos_emb rows 321+ comes from the diagnostic model, bit for bit.
Check: the merged 12,610-position model must give the SAME logits as the diagnostic model on the 321-byte caption+thumbnail prefix,
and the same own-vs-shuffled caption gain (bits per thumbnail) on the diagnostic's val set.
Usage: python model/warmstart_coco4.py DIAG_EMA.pt PILOT3_CKPT_OR_EMA.pt OUT.pt [--thumbdiag DIR --n 300]"""
from __future__ import annotations
import argparse, hashlib, json, sys
from pathlib import Path
import numpy as np
import torch
HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent / "evaluation"), str(HERE.parent / "data")]
from gpt_byte import GPTByte, Config  # noqa: E402
from t2i_core import Layout, make_model_l  # noqa: E402
import train_thumbdiag as TD  # noqa: E402

D_MODEL, N_LAYERS, N_HEADS = 512, 10, 8


def merge(diag_path, p3_path):
    d = torch.load(diag_path, map_location="cpu", weights_only=False)["model"]
    p = torch.load(p3_path, map_location="cpu", weights_only=False)
    p = p["ema"] if "ema" in p else p["model"]
    assert set(d) == set(p), "key mismatch"
    lay = Layout(0, 8)
    out = {}
    for k, v in d.items():
        if k == "pos_emb.weight":
            pv = p[k].float()
            assert v.shape[0] == TD.SEQ and pv.shape[0] == lay.seq, (v.shape, pv.shape)
            out[k] = torch.cat([v.float(), pv[TD.SEQ:]], 0)
        else:
            assert v.shape == p[k].shape, k
            out[k] = v.float().clone()
    return out


def full_model(state):
    m = make_model_l(D_MODEL, N_LAYERS, N_HEADS, "learned", Layout(0, 8))
    m.load_state_dict(state, strict=True)
    return m.eval()


def diag_model(diag_path):
    m = GPTByte(Config(d_model=D_MODEL, n_layers=N_LAYERS, n_heads=N_HEADS, max_seq_len=TD.SEQ, pos_type="learned", tie_embeddings=False))
    m.load_state_dict(torch.load(diag_path, map_location="cpu", weights_only=False)["model"], strict=True)
    return m.eval()


def gain(model, thumbdiag_dir, n, dev):
    """Exactly the diagnostic's eval: val_monitor thumbnails i < n with caption cva[i][(i*7) % len], shuffled = derange(n, 10)."""
    import coco_eval as CE
    z = np.load(Path(thumbdiag_dir) / "thumbs.npz"); cva = json.loads((Path(thumbdiag_dir) / "caps.json").read_text())["val"]
    ev = np.arange(n); caps = [cva[i][(i * 7) % len(cva[i])] for i in ev]; th = z["val"][ev]
    perm = CE.derange(n, 10)
    own = TD.thumb_bits(model, caps, th, dev, bs=50); sh = TD.thumb_bits(model, [caps[k] for k in perm], th, dev, bs=50)
    return TD.paired(sh - own), float(own.mean() / TD.TB)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("diag"); ap.add_argument("p3"); ap.add_argument("out")
    ap.add_argument("--thumbdiag"); ap.add_argument("--n", type=int, default=300)
    a = ap.parse_args()
    torch.set_num_threads(8)
    st = merge(a.diag, a.p3)
    full, dm = full_model(st), diag_model(a.diag)
    x = torch.randint(0, 256, (4, TD.SEQ))
    with torch.no_grad():
        lf, ld = full(x[:, :-1])[0], dm(x[:, :-1])[0]
    diff = float((lf - ld).abs().max())
    print(f"prefix logits max |merged - diag| = {diff:.2e}")
    assert diff < 1e-4, "merged model does not reproduce the diagnostic on the 321-byte prefix"
    res = {"prefix_logit_maxdiff": diff, "diag": a.diag, "p3": a.p3,
           "pos_norm_diag_mean": float(st["pos_emb.weight"][:TD.SEQ].norm(dim=1).mean()),
           "pos_norm_p3_image_mean": float(st["pos_emb.weight"][TD.SEQ:].norm(dim=1).mean())}
    if a.thumbdiag:
        g, bpb = gain(full, a.thumbdiag, a.n, torch.device("cpu"))
        res["gain_own_vs_shuffled"] = g; res["thumb_bpb_own"] = bpb
        print(f"teacher-forced caption->thumb gain own vs shuffled on {a.n} val: {g['bits']:.2f} bits/thumbnail (lo95 {g['lo95']:.2f}), "
              f"thumb bpb {bpb:.3f}")
    torch.save({"model": st, "meta": res}, a.out)
    res["sha256"] = hashlib.sha256(Path(a.out).read_bytes()).hexdigest()
    Path(a.out).with_suffix(".json").write_text(json.dumps(res, indent=1))
    print("WARMSTART_OK", json.dumps({k: v for k, v in res.items() if k not in ("diag", "p3")}))


if __name__ == "__main__":
    main()
