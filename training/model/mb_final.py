#!/usr/bin/env python3
"""MegaByte vs flat final head-to-head (2026-10-12). Same protocol as h2h_cub (written before launch): 256 test captions of the 50 UNSEEN
species (seed-0 draw) + 16 demo captions, cfg 3, seed 1234, same batching. Per arm: CLIP 32-way R@1 + shuffle, KID / small-n FID vs all
real test crops, bird rate, diversity, copy gate vs all train crops (+flips), sampling speed (img/s, wall clock incl. CFG rows).
Paired CLIP win rate megabyte vs flat. Grids: grid-demo.png (flat | megabyte), grid-test.png (flat | megabyte | real), grid-copycheck-{arm}.png."""
from __future__ import annotations
import argparse, json, sys, time
from pathlib import Path
import numpy as np
import os as _os
RES = int(_os.environ.get("BYTE_RES", "64"))   # 2026-10-14 image side (see t2i_core.RES)
import torch
HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent / "evaluation"), str(HERE.parent / "data")]
sys.argv, _ARGV = ["x"], sys.argv
import train_mb_cub as W  # noqa: E402  (installs the arch-aware make_model / sampler)
sys.argv = _ARGV
import megabyte as MBm  # noqa: E402
from t2i_core import layout_of, make_model_l  # noqa: E402
from t2i_sampling import generate_ext  # noqa: E402
import coco_eval as CE  # noqa: E402
from coco64 import CocoData  # noqa: E402
from sampling_sweep import kid, noise_stats  # noqa: E402
from cub_metrics import bird_rate  # noqa: E402
import h2h_cub as H  # noqa: E402


def load(path, dev):
    ck = torch.load(path, map_location="cpu", weights_only=False); s = ck["settings_t2i"]
    if s.get("arch") == "hybrid128":
        import hybrid128 as H128
        m = H128.Hybrid128(layout_of(s).seq, **s["mb"])
    elif s.get("arch") == "hybrid":
        import hybrid_byte as HBm
        m = HBm.HybridByte(layout_of(s).seq, **s["mb"])
    elif s.get("arch") == "hybblk":   # 2026-11-24 D: 48-byte block patches (perm / inv are non-persistent buffers: not in the state dict)
        import hybrid_block as HKm
        m = HKm.HybridBlock(layout_of(s).seq, **s["mb"])
    elif s.get("arch") == "megabyte":
        m = MBm.MegaByte(layout_of(s).seq, **s["mb"])
    else:
        m = W._flat_make(s["d_model"], s["n_layers"], s["n_heads"], s.get("pos", "learned"), layout_of(s))
    m.load_state_dict({k: v.float() if v.is_floating_point() else v for k, v in ck["model"].items()})
    return m.to(dev).eval(), int(ck.get("step", -1))


def _tc(im, th):
    try:
        return CE.TE.thumb_consistency(im, th)
    except Exception as exc:                          # cross-resolution saved arm
        return {"skipped": str(exc)[:120]}


def _sync(empty=False):
    if torch.cuda.is_available():
        torch.cuda.empty_cache() if empty else torch.cuda.synchronize()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--flat", required=True); ap.add_argument("--mb", required=True); ap.add_argument("--data", required=True)
    ap.add_argument("--out", required=True); ap.add_argument("--n", type=int, default=256); ap.add_argument("--seed", type=int, default=1234)
    ap.add_argument("--cfg", type=float, default=3.0); ap.add_argument("--rows", type=int, default=256); ap.add_argument("--labels", default="flat,megabyte")
    a = ap.parse_args(); dev = torch.device(_os.environ.get("MBF_DEVICE", "cuda")); out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    d = CocoData(Path(a.data)); test = np.asarray(d.splits["test"])
    sel = np.sort(np.random.RandomState(0).choice(test, a.n, replace=False))
    tcaps = [d.val_caption(i) for i in sel]; caps = H.DEMO + tcaps; nD = len(H.DEMO)
    clip = CE.Clip(dev)
    fr = CE.inception_feats(d.val64(test).reshape(-1, RES, RES, 3), dev)
    real = d.val64(sel).reshape(-1, RES, RES, 3)
    trp = d.train64(np.arange(len(d.train72))).reshape(-1, RES, RES, 3)
    tr_e = clip.images(trp).to(dev); tr_px = torch.as_tensor(H.down64(trp).reshape(len(trp), -1).astype(np.float32), device=dev)
    B = H.BARS

    def ccs(c):
        return {"clip_copy_rate": float((c["clip_max"] > B["copy_cos"]).mean()), "clip_max_mean": float(c["clip_max"].mean()),
                "pixel_copy_rate": float((c["rmse_min"] < B["pix_rmse"]).mean()), "rmse_min_mean": float(c["rmse_min"].mean())}

    fr64 = fr if RES == 64 else CE.inception_feats(H.down64(d.val64(test)), dev)   # 2026-10-14: 64x64 reference for cross-res arms

    def score(ti, c_):
        ie = clip.images(ti); dv, dup = H.diversity(ie); fg = CE.inception_feats(ti, dev)
        side = CE._sq(ti).shape[1]; ref = fr if side == RES else fr64
        fg64 = fg if side == 64 else CE.inception_feats(H.down64(ti), dev)
        return {"caption": CE.caption_scores(clip, ti, c_), "kid": kid(fg, ref), "kid_at_64": kid(fg64, fr64), "side": int(side),
                "fid_small_n": CE.fid_from_feats(fg, ref), "bird": bird_rate(clip, ti),
                "diversity": dv, "dup_rate": dup, "noise": noise_stats(H.down64(ti)), "clip_each": (ie * clip.texts(c_)).sum(1).numpy().tolist()}

    ccr = H.copy_check(clip, real, tr_e, tr_px, dev)
    res = {"n": len(sel), "cfg": a.cfg, "seed": a.seed, "real": {**score(real, tcaps), "copy": ccs(ccr)}, "arms": {}}
    imgs, cc_all = {}, {}
    LA, LB = a.labels.split(",")
    for arm, path in ((LA, a.flat), (LB, a.mb)):
        if path.endswith(".json"):
            bj = json.loads(Path(path).read_text()); path = bj["ckpt"]
        if path.endswith(".npz"):                     # 2026-10-14: saved samples of an earlier run (same captions/seed/cfg), e.g. hb at 64
            z = np.load(path); im, th = z["images"], z["thumbs"]; step, npar, tg, t16 = -1, None, float("nan"), float("nan")
            assert [str(c) for c in z["captions"]] == caps, "saved samples were drawn for different captions"
        else:
            m, step = load(path, dev); npar = sum(p.numel() for p in m.parameters())
            _sync(); t0 = time.time()
            im, th = generate_ext(m, caps, a.cfg, dev, a.seed, 8, rows=a.rows); _sync(); tg = time.time() - t0
            # single-batch latency probe: 16 captions
            t1 = time.time(); generate_ext(m, caps[:16], a.cfg, dev, a.seed, 8, rows=32); _sync(); t16 = time.time() - t1
            del m; _sync(True)
        np.savez_compressed(out / f"samples-{arm}.npz", images=im, thumbs=th, captions=np.array(caps))
        cc = H.copy_check(clip, im[nD:], tr_e, tr_px, dev); cc_all[arm] = cc; c = ccs(cc)
        gate = c["clip_copy_rate"] <= res["real"]["copy"]["clip_copy_rate"] + B["copy_cos_margin"] and c["pixel_copy_rate"] <= B["pix_rate_max"]
        r = {"ckpt": path, "step": step, "params": npar, **score(im[nD:], tcaps), "demo_bird": bird_rate(clip, im[:nD]), "copy": c, "copy_gate_pass": bool(gate),
             "sample_seconds_272": round(tg, 1), "sample_img_per_s_batched": round(len(caps) / tg, 3), "sample_seconds_16": round(t16, 1),
             "thumb_consistency": _tc(im, th)}
        res["arms"][arm] = r; imgs[arm] = im
        print("ARM", arm, json.dumps({k: r[k] for k in ("step", "params", "kid", "bird", "copy", "copy_gate_pass", "sample_img_per_s_batched")}, default=float),
              "r1", r["caption"]["r1"], "shuffle", r["caption"]["shuffle_r1"], flush=True)
        (out / "mb-h2h.json").write_text(json.dumps(res, indent=1, default=float))
    dM, dF = np.array(res["arms"][LB]["clip_each"]), np.array(res["arms"][LA]["clip_each"])
    res["win_rate_b_vs_a"] = res["megabyte_win_rate_vs_flat"] = float(((dM > dF) + 0.5 * (dM == dF)).mean())
    (out / "mb-h2h.json").write_text(json.dumps(res, indent=1, default=float))
    print("WIN megabyte vs flat", res["megabyte_win_rate_vs_flat"], flush=True)
    H.grid(H.DEMO, [imgs[LA][:nD], imgs[LB][:nD]], [LA, LB], out / "grid-demo.png",
           f"Demo captions, cfg {a.cfg:g}, seed {a.seed}. {LA} vs {LB}", per_row=4)
    H.grid(tcaps[:36], [imgs[LA][nD:nD + 36], imgs[LB][nD:nD + 36], real[:36]], [LA, LB, "real"], out / "grid-test.png",
           f"Test captions of 50 UNSEEN species, first 36 of {len(sel)}", per_row=3)
    for arm in imgs:
        cf = cc_all[arm]; top = np.argsort(-cf["clip_max"])[:16]
        H.grid([f"cos {cf['clip_max'][k]:.3f} rmse {cf['rmse_min'][k]:.0f}" for k in top],
               [imgs[arm][nD:][top], trp[cf["clip_arg"][top]], trp[cf["rmse_arg"][top] % len(trp)]], [arm, "nearest CLIP", "nearest pixel"],
               out / f"grid-copycheck-{arm}.png", f"Copy check ({arm}): 16 most train-like samples next to that training image", per_row=2)
    print("MBH2H_DONE", flush=True)


if __name__ == "__main__":
    main()
