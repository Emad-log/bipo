#!/usr/bin/env python3
"""Birds demo verdict (2026-10-11). Bars written into this file BEFORE launch.
Arms: FT = 109M fine-tuned on CUB (checkpoint = lowest val_monitor bits/dim, from best.json; rule fixed before launch);
      ZS = 109M COCO main final, zero-shot, on the SAME captions (the 'pilot-style baseline').
Captions: 256 test captions (fixed random draw, seed 0, from the 2,433 'test' images of the 50 UNSEEN species; one caption per image) +
16 demo captions (grids only, not scored). cfg 3, temperature 1, seed 1234, same batching for both arms.
Metrics: CLIP 32-way R@1 / R@5 + shuffle control; KID + small-n FID vs ALL 2,433 real test crops (64x64 center); 'is a bird' rate (CLIP
zero-shot argmax over 'a photo of a {c}' for the 80 COCO classes); diversity + near-dupe rate; copy check vs ALL 8,855 train crops
(and their h-flips): CLIP image cosine (max) and pixel RMSE (min); references: the 256 REAL test images of the same captions.
BARS:
  HARD GATE (copy check, FT): CLIP copy rate (max cos to a train crop > 0.95) <= real-test rate + 0.02
                              AND pixel near-copy rate (min RMSE to a train crop or its flip < 12/255 levels) <= 0.01
  PASS = gate AND R@1_FT >= shuffle_FT + 0.10 AND R@1_FT >= R@1_ZS AND KID_FT <= 0.5 x KID_ZS AND bird_FT >= 0.80 AND bird_FT >= bird_ZS
  FAIL = gate fails OR KID_FT >= KID_ZS OR bird_FT < 0.50 OR R@1_FT <= shuffle_FT + 0.03
  else GRAY.
LONG RUN (2026-10-11, added before the long run's launch): optional 3rd arm "ft1400" = the first birds fine-tune (step 1400). ZS and ft1400
samples can be REUSED from the first test's npz files (--zs-npz / --prev-npz; same captions, cfg, seed and batching -> identical sampling;
captions are checked). The verdict above is unchanged and is computed for the long fine-tune (ft) vs ZS. vs step 1400 (reported, not a
bar): paired CLIP win rate ft vs ft1400 on the 256 captions, and IMPROVED = KID_ft < KID_ft1400 AND bird_ft > bird_ft1400.
Outputs: h2h.json, samples-{ft,zs}.npz, grid-demo.png (ZS | FT), grid-test.png (ZS | FT | real), grid-copycheck.png (16 FT samples with the
highest CLIP similarity next to their nearest train crop), gif-ft-demo.gif (real FT samples replayed in the order the model wrote them)."""
from __future__ import annotations
import argparse, json, sys, time
from pathlib import Path
import numpy as np
import os as _os
RES = int(_os.environ.get("BYTE_RES", "64"))   # 2026-10-14 image side (see t2i_core.RES)
import torch
ROOT = Path(__file__).resolve().parents[1]
for p in ("model", "data", "evaluation"):
    sys.path.insert(0, str(ROOT / p))
from t2i_core import layout_of, make_model_l  # noqa: E402
from t2i_sampling import generate_ext  # noqa: E402
import coco_eval as CE  # noqa: E402
from coco64 import CocoData  # noqa: E402
from sampling_sweep import noise_stats, kid  # noqa: E402
from cub_metrics import bird_rate  # noqa: E402

DEMO = ["a small red bird with black wings", "a yellow bird with a short beak", "a bright blue bird with a white belly",
        "a black bird with a long tail and red eyes", "a small brown bird with white stripes on its head", "a green bird with a yellow throat",
        "a white bird with a long orange beak", "a gray bird with a black crown and white cheeks", "an orange bird with black and white wings",
        "a large black and white seabird with a hooked bill", "a tiny hummingbird with a red throat", "a brown bird standing on a branch",
        "a yellow and black bird perched on a wire", "a red bird with a crest on its head", "a duck with a green head swimming in water",
        "a white bird with gray wings flying over the ocean"]
BARS = {"copy_cos": 0.95, "copy_cos_margin": 0.02, "pix_rmse": 12.0, "pix_rate_max": 0.01, "r1_over_shuffle": 0.10, "kid_ratio": 0.5,
        "bird_min": 0.80, "fail_bird": 0.50, "fail_r1_over_shuffle": 0.03}


def load(path, dev):
    ck = torch.load(path, map_location="cpu", weights_only=False); s = ck["settings_t2i"]
    m = make_model_l(s["d_model"], s["n_layers"], s["n_heads"], s.get("pos", "learned"), layout_of(s))
    m.load_state_dict({k: v.float() if v.is_floating_point() else v for k, v in ck["model"].items()}); return m.to(dev).eval(), int(ck.get("step", -1))


def diversity(e):
    s = (e @ e.T).numpy(); n = len(s); np.fill_diagonal(s, -1)
    return float(1 - (s.sum() + n) / (n * (n - 1))), float((s.max(1) > 0.95).mean())


@torch.no_grad()

def down64(imgs):
    """2026-10-14 LIGHT copy check: (n, RES, RES, 3) or (n, RES*RES*3) uint8 -> (n, 64, 64, 3) uint8 area mean (identity at 64).
    Pixel copy distances are always taken at 64x64 (same RMSE threshold as every earlier run, 4x less GPU memory at 128)."""
    a = np.asarray(imgs); side = a.shape[1] if a.ndim == 4 else int(round((a.shape[1] / 3) ** 0.5))
    a = a.reshape(len(a), side, side, 3)
    if side == 64:
        return a
    f = side // 64
    return (a.reshape(len(a), 64, f, 64, f, 3).astype(np.float32).mean((2, 4)) + 0.5).astype(np.uint8)

def copy_check(clip, imgs, tr_e, tr_px, dev):
    e = clip.images(imgs).to(dev); cs = (e @ tr_e.T); cmax, carg = cs.max(1)
    x = torch.as_tensor(down64(imgs).astype(np.float32).reshape(len(imgs), -1), device=dev)
    best = torch.full((len(imgs),), 1e9, device=dev); barg = torch.zeros(len(imgs), dtype=torch.long, device=dev)
    for flip in (False, True):
        t = tr_px.view(-1, 64, 64, 3).flip(2).reshape(len(tr_px), -1) if flip else tr_px
        for b in range(0, len(t), 1024):
            d = torch.cdist(x, t[b:b + 1024]) / np.sqrt(x.shape[1])
            v, k = d.min(1); upd = v < best; best = torch.where(upd, v, best); barg = torch.where(upd, k + b, barg)
    return {"clip_max": cmax.cpu().numpy(), "clip_arg": carg.cpu().numpy(), "rmse_min": best.cpu().numpy(), "rmse_arg": barg.cpu().numpy()}


def grid(caps, cols, labels, path, title, scale=2, per_row=4):
    from PIL import Image, ImageDraw
    k = len(cols); cw, ch = (RES * scale + 4) * k + 8, RES * scale + 14 + 26
    rows = (len(caps) + per_row - 1) // per_row
    can = Image.new("RGB", (cw * per_row, ch * rows + 20), "white"); dr = ImageDraw.Draw(can); dr.text((4, 4), title, fill="black")
    for i, cap in enumerate(caps):
        x, y = (i % per_row) * cw, 20 + (i // per_row) * ch
        for j in range(k):
            im = Image.fromarray(np.asarray(cols[j][i], np.uint8)).resize((RES * scale, RES * scale), Image.Resampling.NEAREST)
            can.paste(im, (x + j * (RES * scale + 4), y + 14)); dr.text((x + j * (RES * scale + 4) + 2, y + 1), labels[j], fill="black")
        dr.text((x + 2, y + RES * scale + 15), cap[:44], fill="black")
    can.save(path)


def gif(path, caps, imgs, thumbs, scale=3):
    """Replays REAL samples in the order the model wrote them: 8x8 thumbnail first (shown upscaled), then the 64x64 image top row first."""
    from PIL import Image, ImageDraw
    n = len(caps); S = RES * scale; frames, durs = [], []
    steps = [("thumb", 0)] + [("rows", r) for r in range(0, 65, 2)]
    for kind, r in steps:
        can = Image.new("RGB", (n * (S + 8), S + 46), "white"); dr = ImageDraw.Draw(can)
        for i in range(n):
            th = Image.fromarray(np.asarray(thumbs[i], np.uint8)).resize((S, S), Image.Resampling.NEAREST)
            base = np.asarray(th).copy() if kind == "thumb" or r < 64 else None
            if kind == "rows":
                a = np.asarray(th).copy(); full = np.asarray(Image.fromarray(np.asarray(imgs[i], np.uint8)).resize((S, S), Image.Resampling.NEAREST))
                a[:r * scale] = full[:r * scale]; a[r * scale:] = (a[r * scale:] * 0.45 + 140).astype(np.uint8); base = a
            can.paste(Image.fromarray(base), (i * (S + 8), 14)); dr.text((i * (S + 8) + 2, S + 16), caps[i][:34], fill="black")
        msg = ("step 1: the model writes an 8x8 sketch (192 bytes)" if kind == "thumb" else
               f"step 2: raw RGB bytes, row {r}/64 ({r * 192:,}/12,288 bytes); faded = sketch, not written yet")
        dr.text((4, 1), "raw-byte model drawing birds | " + msg, fill="black"); frames.append(can); durs.append(1200 if kind == "thumb" else 110)
    durs[-1] = 2500
    frames[0].save(path, save_all=True, append_images=frames[1:], duration=durs, loop=0, optimize=True)


def verdict(F, Z, cc_ft, cc_real):
    g1 = cc_ft["clip_copy_rate"] <= cc_real["clip_copy_rate"] + BARS["copy_cos_margin"]
    g2 = cc_ft["pixel_copy_rate"] <= BARS["pix_rate_max"]
    c = {"gate_clip_copy": {"need": f"<= real {cc_real['clip_copy_rate']:.3f} + {BARS['copy_cos_margin']}", "value": cc_ft["clip_copy_rate"], "pass": g1},
         "gate_pixel_copy": {"need": f"<= {BARS['pix_rate_max']}", "value": cc_ft["pixel_copy_rate"], "pass": g2},
         "r1_vs_shuffle": {"need": f">= shuffle {F['caption']['shuffle_r1']:.3f} + {BARS['r1_over_shuffle']}", "value": F["caption"]["r1"],
                           "pass": F["caption"]["r1"] >= F["caption"]["shuffle_r1"] + BARS["r1_over_shuffle"]},
         "r1_vs_zs": {"need": f">= ZS {Z['caption']['r1']:.3f}", "value": F["caption"]["r1"], "pass": F["caption"]["r1"] >= Z["caption"]["r1"]},
         "kid": {"need": f"<= {BARS['kid_ratio']} x ZS {Z['kid'][0]:.5f}", "value": F["kid"][0], "pass": F["kid"][0] <= BARS["kid_ratio"] * Z["kid"][0]},
         "bird": {"need": f">= {BARS['bird_min']} and >= ZS {Z['bird']['rate']:.3f}", "value": F["bird"]["rate"],
                  "pass": F["bird"]["rate"] >= BARS["bird_min"] and F["bird"]["rate"] >= Z["bird"]["rate"]}}
    if all(v["pass"] for v in c.values()):
        v = "PASS"
    elif (not (g1 and g2) or F["kid"][0] >= Z["kid"][0] or F["bird"]["rate"] < BARS["fail_bird"]
          or F["caption"]["r1"] <= F["caption"]["shuffle_r1"] + BARS["fail_r1_over_shuffle"]):
        v = "FAIL"
    else:
        v = "GRAY"
    return v, c


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ft", required=True); ap.add_argument("--zs", required=True); ap.add_argument("--data", required=True)
    ap.add_argument("--out", required=True); ap.add_argument("--n", type=int, default=256); ap.add_argument("--seed", type=int, default=1234)
    ap.add_argument("--zs-npz"); ap.add_argument("--prev-npz"); ap.add_argument("--prev-ckpt"); ap.add_argument("--prev-label", default="ft step 1400")
    ap.add_argument("--cfg", type=float, default=3.0); ap.add_argument("--rows", type=int, default=256); ap.add_argument("--device", default="cuda")
    a = ap.parse_args()
    dev = torch.device(a.device); out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    ft = a.ft
    if ft.endswith(".json"):
        ft = json.loads(Path(ft).read_text())["ckpt"]
    d = CocoData(Path(a.data)); test = np.asarray(d.splits["test"])
    sel = np.sort(np.random.RandomState(0).choice(test, a.n, replace=False))
    tcaps = [d.val_caption(i) for i in sel]; caps = DEMO + tcaps; nD = len(DEMO)
    clip = CE.Clip(dev)
    fr = CE.inception_feats(d.val64(test).reshape(-1, RES, RES, 3), dev)
    real = d.val64(sel).reshape(-1, RES, RES, 3)
    trp = d.train64(np.arange(len(d.train72))).reshape(-1, RES, RES, 3)
    tr_e = clip.images(trp).to(dev); tr_px = torch.as_tensor(down64(trp).reshape(len(trp), -1).astype(np.float32), device=dev)

    def cc_summary(c):
        return {"clip_copy_rate": float((c["clip_max"] > BARS["copy_cos"]).mean()), "clip_max_mean": float(c["clip_max"].mean()),
                "pixel_copy_rate": float((c["rmse_min"] < BARS["pix_rmse"]).mean()), "rmse_min_mean": float(c["rmse_min"].mean()),
                "rmse_min_p5": float(np.percentile(c["rmse_min"], 5))}

    def score(ti, caps_):
        ie = clip.images(ti); dv, dup = diversity(ie); fg = CE.inception_feats(ti, dev)
        return {"caption": CE.caption_scores(clip, ti, caps_), "kid": kid(fg, fr), "fid_small_n": CE.fid_from_feats(fg, fr),
                "bird": bird_rate(clip, ti), "diversity": dv, "dup_rate": dup, "noise": noise_stats(down64(ti)),
                "clip_each": (ie * clip.texts(caps_)).sum(1).numpy().tolist()}

    res = {"bars": BARS, "n": len(sel), "cfg": a.cfg, "seed": a.seed, "ft_ckpt": ft, "zs_ckpt": a.zs, "arms": {}}
    ccr = copy_check(clip, real, tr_e, tr_px, dev); res["real"] = {**score(real, tcaps), "copy": cc_summary(ccr)}
    print("REAL", json.dumps({k: res["real"][k] for k in ("kid", "bird", "copy")}, default=float), "r1", res["real"]["caption"]["r1"], flush=True)
    imgs, ths, ccs = {}, {}, {}
    arms = [("zs", a.zs, a.zs_npz)] + ([("ft1400", a.prev_ckpt, a.prev_npz)] if a.prev_npz else []) + [("ft", ft, None)]
    for arm, path, npz in arms:
        if npz:
            z = np.load(npz); assert [str(c) for c in z["captions"]] == caps, f"{arm} npz captions differ"
            im, th, tg, step = z["images"], z["thumbs"], None, (int(Path(path).stem.split("step")[-1]) if path and "step" in Path(path).stem else -1)
        else:
            m, step = load(path, dev); t0 = time.time()
            im, th = generate_ext(m, caps, a.cfg, dev, a.seed, 8, rows=a.rows); tg = round(time.time() - t0, 1)
            del m; torch.cuda.empty_cache()
        np.savez_compressed(out / f"samples-{arm}.npz", images=im, thumbs=th, captions=np.array(caps))
        cc = copy_check(clip, im[nD:], tr_e, tr_px, dev); ccs[arm] = cc
        r = {"ckpt": path, "step": step, **score(im[nD:], tcaps), "demo_bird": bird_rate(clip, im[:nD]), "copy": cc_summary(cc),
             "thumb_consistency": CE.TE.thumb_consistency(im, th), "seconds_gen": tg}
        res["arms"][arm] = r; imgs[arm], ths[arm] = im, th
        print("ARM", arm, json.dumps({k: r[k] for k in ("step", "kid", "fid_small_n", "bird", "copy", "diversity", "dup_rate", "seconds_gen")},
                                     default=float), "r1", r["caption"]["r1"], "shuffle", r["caption"]["shuffle_r1"], flush=True)
        (out / "h2h.json").write_text(json.dumps(res, indent=1, default=float))
    v, c = verdict(res["arms"]["ft"], res["arms"]["zs"], res["arms"]["ft"]["copy"], res["real"]["copy"])
    res["verdict"], res["criteria"] = v, c
    if "ft1400" in res["arms"]:
        P, F = res["arms"]["ft1400"], res["arms"]["ft"]
        dF, dP = np.array(F["clip_each"]), np.array(P["clip_each"])
        res["vs_ft1400"] = {"win_rate": float(((dF > dP) + 0.5 * (dF == dP)).mean()), "kid": [F["kid"][0], P["kid"][0]],
                            "bird": [F["bird"]["rate"], P["bird"]["rate"]], "r1": [F["caption"]["r1"], P["caption"]["r1"]],
                            "improved": bool(F["kid"][0] < P["kid"][0] and F["bird"]["rate"] > P["bird"]["rate"])}
        print("VS_FT1400", json.dumps(res["vs_ft1400"]), flush=True)
    (out / "h2h.json").write_text(json.dumps(res, indent=1, default=float))
    print("VERDICT", v, json.dumps(c, default=float), flush=True)
    order = [k for k in ("zs", "ft1400", "ft") if k in imgs]; lab = {"zs": "zero-shot", "ft1400": a.prev_label, "ft": f"ft step {res['arms']['ft']['step']}"}
    grid(DEMO, [imgs[k][:nD] for k in order], [lab[k] for k in order], out / "grid-demo.png",
         f"Demo captions (made up), cfg {a.cfg:g}, seed {a.seed}. COCO 109M as is vs fine-tuned on CUB birds", per_row=4 if len(order) == 2 else 2)
    grid(tcaps[:36], [imgs[k][nD:nD + 36] for k in order] + [real[:36]], [lab[k] for k in order] + ["real"], out / "grid-test.png",
         f"Test captions of 50 UNSEEN species, first 36 of {len(sel)} | verdict {v}", per_row=3 if len(order) == 2 else 2)
    cf = ccs["ft"]; top = np.argsort(-cf["clip_max"])[:16]
    grid([f"cos {cf['clip_max'][k]:.3f} rmse {cf['rmse_min'][k]:.0f}" for k in top],
         [imgs["ft"][nD:][top], trp[cf["clip_arg"][top]], trp[cf["rmse_arg"][top] % len(trp)]], ["fine-tune", "nearest CLIP", "nearest pixel"],
         out / "grid-copycheck.png", "Copy check: the 16 fine-tune samples most similar to ANY training image, next to that training image", per_row=2)
    gi = [0, 1, 2, 5, 8, 14]
    gif(out / "gif-ft-demo.gif", [DEMO[i] for i in gi], imgs["ft"][gi], ths["ft"][gi])
    print("H2H_DONE", flush=True)


if __name__ == "__main__":
    main()
