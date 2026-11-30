#!/usr/bin/env python3
"""p4x warm start (2026-10-20, plan section 1 "init"): stage-1 flat front (train_hb_thumbdiag EMA) + a RANDOM image path -> one
HybridByte init. Unlike warm_hybrid.py there is NO mbcc copy (hb-64 / p1f had their image path copied from mbcc-pre; the p4x pilot
arms are image-path-from-scratch for BOTH 1x and 4x, so only size differs between them).
  from the S1 FRONT : f_emb, f_head, g_pos rows 0..323, all global blocks, g_norm
  RANDOM (seeded)   : g_emb, g_pad, g2l, l_emb, l_start, l_blocks, l_norm, lm_head, g_pos rows 324.. (MegaByte._init: N(0, 0.02), zeros)
Checks (asserted): front logits == the S1 model on the 321-byte prefix (< 1e-4); full forward finite; init image bits/byte on random
bytes within 0.5 of uniform (8.0); check total bits at init before renting a GPU.
Usage: python model/warm_hybrid_scratch.py FRONT_EMA.pt OUT.pt --mb JSON [--front-mb JSON] [--seed 17] [--thumbdiag DIR --n 1000]
2026-11-21 (bigpatch): --front-mb = the S1 front's own shape when it differs from --mb in the RANDOM (image-path) part only, e.g. a
bigger local decoder (d_local / n_local / h_local) on the same 960x7 global. Every FRONT-sourced key must still match in shape; the
RANDOM keys come from the fresh --mb model anyway, so their shape in the front file is irrelevant. Default --front-mb = --mb (old behaviour)."""
from __future__ import annotations
import argparse, hashlib, json, math, sys
from pathlib import Path
import torch
import torch.nn.functional as F
HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent / "evaluation"), str(HERE.parent / "data")]
import hybrid_byte as HB  # noqa: E402
RANDOM = ("g_emb.", "g_pad", "g2l.", "l_emb.", "l_start", "l_blocks.", "l_norm.", "lm_head.")
SEQ = 12610


def build(front_sd, mb, seed=17, front_mb=None):
    torch.manual_seed(seed)
    fresh = HB.HybridByte(SEQ, **mb)                                   # seeded random init (the image path comes from here)
    st = fresh.state_dict()
    if front_mb is None or front_mb == mb:                            # old behaviour: identical key sets
        assert set(st) == set(front_sd), "front ckpt keys != hybrid keys (wrong --mb?)"
    else:                                                             # bigger local decoder: only image-path (RANDOM) keys may differ
        diff = {k for k in set(mb) | set(front_mb) if mb.get(k) != front_mb.get(k)}
        assert diff <= {"d_local", "n_local", "h_local"}, f"--front-mb differs from --mb outside the local decoder: {sorted(diff)}"
        fk = lambda d: {k for k in d if not k.startswith(RANDOM)}  # noqa: E731
        assert fk(st) == fk(front_sd), "front-sourced keys differ between the front ckpt and --mb"
    src = {}
    for k in st:
        if k.startswith(RANDOM):
            src[k] = "random"; continue
        assert front_sd[k].shape == st[k].shape, (k, front_sd[k].shape, st[k].shape)
        if k == "g_pos.weight":
            w = st[k].clone(); w[:HB.NF] = front_sd[k][:HB.NF]; st[k] = w; src[k] = "front[:324] + random[324:]"
        else:
            st[k] = front_sd[k].clone(); src[k] = "front"
    m = HB.HybridByte(SEQ, **mb); m.load_state_dict(st, strict=True)
    return m, src


def checks(m, front_sd, mb, dev, front_mb=None):
    f = HB.HybridByte(SEQ, **(front_mb or mb)); f.load_state_dict(front_sd, strict=True); f.to(dev).eval(); m.to(dev).eval()
    g = torch.Generator().manual_seed(0)
    x = torch.randint(0, 256, (2, 321), generator=g).to(dev)
    with torch.no_grad():
        diff = float((m(x[:, :-1])[0] - f(x[:, :-1])[0]).abs().max())
        y = torch.randint(0, 256, (1, SEQ), generator=g).to(dev)
        lg = m(y[:, :-1])[0].float()
        ce = F.cross_entropy(lg[0, HB.NF - 1:], y[0, HB.NF:], reduction="mean").item() / math.log(2)
    del f
    return {"prefix_logit_maxdiff": diff, "full_forward_finite": bool(torch.isfinite(lg).all()), "init_image_bits_per_byte_random": ce}


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("front"); ap.add_argument("out"); ap.add_argument("--mb", required=True); ap.add_argument("--seed", type=int, default=17)
    ap.add_argument("--front-mb", default=None, help="S1 front shape if its local decoder differs from --mb (default: --mb)")
    ap.add_argument("--thumbdiag"); ap.add_argument("--n", type=int, default=1000)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    a = ap.parse_args(argv); dev = torch.device(a.device); mb = json.loads(a.mb); fmb = json.loads(a.front_mb) if a.front_mb else None
    fr = {k: v.float() for k, v in torch.load(a.front, map_location="cpu", weights_only=False)["model"].items()}
    m, src = build(fr, mb, a.seed, fmb)
    res = checks(m, fr, mb, dev, fmb)
    print(f"front logits max |warm - S1| = {res['prefix_logit_maxdiff']:.2e}; full forward finite={res['full_forward_finite']}; "
          f"init image bits/byte (random bytes) {res['init_image_bits_per_byte_random']:.3f} (uniform 8)", flush=True)
    assert res["prefix_logit_maxdiff"] < 1e-4 and res["full_forward_finite"] and abs(res["init_image_bits_per_byte_random"] - 8.0) < 0.5, res
    res.update(front=a.front, seed=a.seed, mb=mb, front_mb=fmb or mb, params=sum(p.numel() for p in m.parameters()),
               sources={v: sum(1 for s in src.values() if s == v) for v in set(src.values())})
    if a.thumbdiag:
        import warmstart_coco4 as W4
        g, bpb = W4.gain(m, a.thumbdiag, a.n, dev)
        res["gain_own_vs_shuffled"] = g; res["thumb_bpb_own"] = bpb
    S = {"arch": "hybrid", "mb": mb, "thumb": 8, "order": "raster", "warm": "front S1 + random image path (warm_hybrid_scratch)"}
    torch.save({"model": {k: v.cpu() for k, v in m.state_dict().items()}, "settings_t2i": S, "step": 0, "warm_from": [a.front, f"random seed {a.seed}"]}, a.out)
    res["sha256"] = hashlib.sha256(Path(a.out).read_bytes()).hexdigest()
    Path(a.out).with_suffix(".json").write_text(json.dumps(res, indent=1))
    print("HB_WARM_SCRATCH_OK " + json.dumps(res), flush=True)


if __name__ == "__main__":
    main()
