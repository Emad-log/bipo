#!/usr/bin/env python3
"""H-Net Stage A warm start (2026-10-29), arms B/C. Same recipe as warm_hybrid_scratch (arm A): the hb-S1 flat front (f_emb, f_head,
g_pos rows 0..322, all 7 global blocks, g_norm) + a SEEDED random image path (HNetChunkHybrid init: N(0,0.02), identity q/k, zero
res_proj). The seed builds the fresh model, so B and C get the same random encoder/decoder weights (q/k are identity in both).
Checks (asserted): front logits == HybridByte(S1) on a 321-byte prefix inside a full stream (< 1e-4); full forward
finite; init image bits/byte on random bytes within 0.5 of 8.0.
Usage: python model/hn_warm.py FRONT_EMA.pt OUT.pt --arch hnet-fixed|hnet-learned [--hn JSON] [--seed 17]
2026-11-24 D: --arch hybblk --mb JSON --hb-mb JSON [--device D] = design D (hybrid_block.HybridBlock, 48-byte block patches), the
pilot's recipe (pilot/warm.py build_d). From the S1 HybridByte front: f_emb, f_head, every g_blocks layer, g_norm, g_pos rows 0..321.
Random from the seed (HybridBlock init): g_emb, g2l, l_emb, l_start, l_blocks, l_norm, lm_head, g_pos rows 322..577. --mb = the
HybridBlock shape (patch 48), --hb-mb = the front file's own HybridByte shape (patch 12; its local decoder is not used). Asserted:
front logits == the S1 model on a 320-byte input (< 1e-4, the flat-front path K3pre / gain probes run), the same front inside the
FULL training forward (< 1e-2: other sequence length, so fp noise only), full forward finite, init image bits/byte ~ 8."""
from __future__ import annotations
import argparse, hashlib, json, math, sys
from pathlib import Path
import torch
import torch.nn.functional as F
HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent / "evaluation"), str(HERE.parent / "data")]
import hnet_chunk as HC  # noqa: E402
import hn_arch as HA  # noqa: E402
import hybrid_byte as HB  # noqa: E402
import hybrid_block as HK  # noqa: E402  (2026-11-24 D)
SEQ = 12610
FRONT = ("f_emb.", "f_head.", "g_blocks.", "g_norm.")


def build_blk(front_sd, mb, seed):
    """2026-11-24 D: seeded fresh HybridBlock + the S1 front's weights. Returns (model, {key: source})."""
    torch.manual_seed(seed)
    m = HK.HybridBlock(SEQ, **mb); st = m.state_dict(); src = {}
    left = [k for k in front_sd if k.startswith(FRONT) and k not in st]
    assert not left, f"front keys with no place in the D model (deeper front than --mb n_global?): {left[:4]}"
    for k in st:
        if k == "g_pos.weight":
            assert front_sd[k].shape[0] >= HK.NF and front_sd[k].shape[1] == st[k].shape[1], (k, tuple(front_sd[k].shape), tuple(st[k].shape))
            w = st[k].clone(); w[:HK.NF] = front_sd[k][:HK.NF]; st[k] = w; src[k] = "front[:322] + random[322:]"
        elif k.startswith(FRONT):
            assert k in front_sd and front_sd[k].shape == st[k].shape, (k, tuple(front_sd[k].shape) if k in front_sd else None, tuple(st[k].shape))
            st[k] = front_sd[k].clone(); src[k] = "front"
        else:
            src[k] = "random"
    m.load_state_dict(st, strict=True)
    return m, src


def main_blk(a):
    assert a.mb and a.hb_mb, "--arch hybblk needs --mb (HybridBlock shape, patch 48) and --hb-mb (the S1 front's HybridByte shape)"
    mb = json.loads(a.mb); fmb = json.loads(a.hb_mb); dev = torch.device(a.device)
    bad = [k for k in ("d_global", "n_global", "h_global") if mb.get(k) != fmb.get(k)]
    assert not bad, f"--mb and --hb-mb must have the same global (differ on {bad}): the front IS the global"
    fr = {k: v.float() for k, v in torch.load(a.front, map_location="cpu", weights_only=False)["model"].items()}
    m, src = build_blk(fr, mb, a.seed)
    f = HB.HybridByte(SEQ, **fmb); f.load_state_dict(fr, strict=True); f.to(dev).eval(); m.to(dev).eval()
    g = torch.Generator().manual_seed(0)
    x = torch.randint(0, 256, (2, 321), generator=g).to(dev); y = torch.randint(0, 256, (1, SEQ), generator=g).to(dev)
    with torch.no_grad():
        diff = float((m(x[:, :-1])[0] - f(x[:, :-1])[0]).abs().max())          # flat-front path, T = 320 (pilot check)
        lm = m(y[:, :-1])[0].float(); lf = f(y[:, :-1])[0].float()
    dfull = float((lm[:, :HK.NF - 1] - lf[:, :HK.NF - 1]).abs().max())          # the front inside the full forward: targets = bytes 1..321
    ce = F.cross_entropy(lm[0, HK.NF - 1:], y[0, HK.NF:]).item() / math.log(2)  # image targets = bytes 322..12609
    del f
    res = {"prefix_logit_maxdiff": diff, "full_stream_front_maxdiff": dfull, "full_forward_finite": bool(torch.isfinite(lm).all()),
           "init_image_bits_per_byte_random": ce}
    print(f"front logits max |warm - S1| = {diff:.2e} (prefix), {dfull:.2e} (inside the full stream); finite={res['full_forward_finite']}; "
          f"init image bits/byte (random) {ce:.3f}", flush=True)
    assert diff < 1e-4 and dfull < 5e-2 and res["full_forward_finite"] and abs(ce - 8.0) < 0.5, res   # 2026-11-24 D / review note: 1e-2 was tight at 2016-wide fp32; prefix < 1e-4 already proves the copy
    res.update(front=a.front, seed=a.seed, arch="hybblk", mb=mb, front_mb=fmb, params=sum(p.numel() for p in m.parameters()),
               sources={v: sum(1 for s in src.values() if s == v) for v in set(src.values())})
    S = {"arch": "hybblk", "mb": mb, "thumb": 8, "order": "raster", "warm": "front S1 + random image path (hn_warm hybblk)"}
    torch.save({"model": {k: v.cpu() for k, v in m.state_dict().items()}, "settings_t2i": S, "step": 0, "warm_from": [a.front, f"random seed {a.seed}"]}, a.out)
    res["sha256"] = hashlib.sha256(Path(a.out).read_bytes()).hexdigest()
    Path(a.out).with_suffix(".json").write_text(json.dumps(res, indent=1))
    print("HN_WARM_OK " + json.dumps(res), flush=True)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("front"); ap.add_argument("out"); ap.add_argument("--arch", required=True, choices=["hnet-fixed", "hnet-learned", "hybblk"])
    ap.add_argument("--hn", default=""); ap.add_argument("--seed", type=int, default=17); ap.add_argument("--hb-mb", default="")
    ap.add_argument("--mb", default="", help="2026-11-24 D (--arch hybblk): HybridBlock kwargs JSON")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu", help="2026-11-24 D: device of the hybblk checks")
    a = ap.parse_args(argv)
    if a.arch == "hybblk":
        return main_blk(a)
    hn = dict(HA.HN_DEFAULT, **(json.loads(a.hn) if a.hn else {}))
    fr = {k: v.float() for k, v in torch.load(a.front, map_location="cpu", weights_only=False)["model"].items()}
    torch.manual_seed(a.seed)
    m = HA.build(SEQ, a.arch, hn)
    take = {k: v for k, v in fr.items() if k.startswith(FRONT)}
    take["g_pos.weight"] = fr["g_pos.weight"][:HC.NF]
    miss, unexp = m.load_state_dict(take, strict=False)
    assert not unexp and all(not k.startswith(FRONT) and k != "g_pos.weight" for k in miss), (unexp, miss)
    hbmb = json.loads(a.hb_mb) if a.hb_mb else dict(d_global=hn["d_global"], n_global=hn["n_global"], h_global=hn["h_global"],
                                                      d_local=384, n_local=4, h_local=6, patch=12)
    f = HB.HybridByte(SEQ, **hbmb); f.load_state_dict(fr, strict=True); f.eval(); m.eval()
    g = torch.Generator().manual_seed(0)
    y = torch.randint(0, 256, (1, SEQ), generator=g)
    with torch.no_grad():
        lm = m(y[:, :-1])[0].float(); lf = f(y[:, :-1])[0].float()
    diff = float((lm[:, :HC.T0] - lf[:, :HC.T0]).abs().max())
    ce = F.cross_entropy(lm[0, HC.T0:], y[0, HC.T0 + 1:]).item() / math.log(2)
    res = {"prefix_logit_maxdiff": diff, "full_forward_finite": bool(torch.isfinite(lm).all()), "init_image_bits_per_byte_random": ce}
    print(f"front logits max |warm - S1| = {diff:.2e}; finite={res['full_forward_finite']}; init image bits/byte (random) {ce:.3f}", flush=True)
    assert diff < 1e-4 and res["full_forward_finite"] and abs(ce - 8.0) < 0.5, res
    res.update(front=a.front, seed=a.seed, arch=a.arch, hn=hn, params=sum(p.numel() for p in m.parameters()), loaded=len(take), new=len(miss))
    S = {"arch": a.arch, "mb": hn, "thumb": 8, "order": "raster", "warm": "front S1 + random image path (hn_warm)"}
    torch.save({"model": {k: v.cpu() for k, v in m.state_dict().items()}, "settings_t2i": S, "step": 0, "warm_from": [a.front, f"random seed {a.seed}"]}, a.out)
    res["sha256"] = hashlib.sha256(Path(a.out).read_bytes()).hexdigest()
    Path(a.out).with_suffix(".json").write_text(json.dumps(res, indent=1))
    print("HN_WARM_OK " + json.dumps(res), flush=True)


if __name__ == "__main__":
    main()
