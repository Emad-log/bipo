#!/usr/bin/env python3
"""Evaluation for the byte-level text-to-image run on 3dshapes (Option S).

Pre-declared metrics (all on samples generated from CANONICAL captions):
  * attribute accuracy on HELD-OUT combinations (tier pair: unseen colour+shape; tier triple: unseen object/floor/wall
    colour triple) vs SEEN combinations (val), scored by the frozen CNN judge (evaluation/shapes_judge.py)
  * guidance sweep (cfg 1..4); chance = 10% for colours, 25% shape, 25% size word
  * controls: (a) caption-shuffle - the same samples scored against a random permutation of the captions;
              (b) null caption - samples with an empty caption scored against the held-out targets;
              (c) teacher-forced caption information: NLL(image | null or shuffled caption) - NLL(image | true caption),
                  bits per image, paired, with 95% CI (the caption can carry at most log2(480000) = 18.9 bits)
  * word-swap grids: one word changed per column, same random numbers per column (shared_noise)
Thumbnail-first models (--thumb T, 2026-10-09): the model writes a TxT thumbnail before the image. Teacher-forced numbers then score
thumbnail + image bytes ("dbits", "gain_bits_*") and ALSO image bytes only ("*_image_only"); samples also report how well each
image matches its own sampled thumbnail (thumb_consistency, mean abs byte difference, vs a shuffled baseline).
Standalone: python evaluation/t2i_eval.py SNAPSHOT --data DIR --out DIR [--device cuda] [--n 200]
"""
from __future__ import annotations
import argparse, json, math, sys, time
from pathlib import Path
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
for p in ("model", "data", "evaluation"):
    sys.path.insert(0, str(ROOT / p))
from shapes3d import caption, HUES, SHAPES, ShapesData  # noqa: E402
from t2i_core import encode_captions, sample_images, eval_nll, PREFIX, make_model, to_stream, from_stream  # noqa: E402
from t2i_core import Layout, sample_images_l, eval_nll_l, make_model_l, eval_nll_parts, thumbnail  # noqa: E402
from shapes_judge import load_judge, predict, score  # noqa: E402

LN2 = math.log(2)
BASE = dict(floor=2, wall=7, scale=6, orient=7)           # yellow floor, indigo walls, large, seen from the front


def _f(floor=2, wall=7, obj=0, scale=6, shape=0, orient=7):
    return (floor, wall, obj, scale, shape, orient)


WORD_SWAPS = {   # name -> list of factor tuples (floor, wall, object, scale, shape, orientation)
    "object_colour_cube": [_f(obj=o) for o in range(10)],                       # col 0 = red cube (never seen)
    "shape_red": [_f(obj=0, shape=s) for s in range(4)],                        # red cube unseen; others seen
    "floor_colour_red_cube": [_f(floor=fl, obj=0) for fl in range(10)],         # every column unseen (red cube)
    "wall_colour_blue_sphere": [_f(wall=w, obj=6, shape=2) for w in range(10)], # every column unseen (blue sphere)
    "size_purple_capsule": [_f(obj=8, shape=3, scale=s) for s in (0, 2, 4, 6)], # every column unseen (purple capsule)
}


def canon(fs):
    return [caption(f, canonical=True) for f in fs]


@torch.no_grad()
def generate(model, caps, cfg_w, rows, dev, seed, shared_noise=False, order="raster", repeat=0, thumb=0, return_thumbs=False):
    """captions -> uint8 (N,64,64,3) in NATURAL (top-down) orientation, whatever the stream order the model writes in.
    rows = max sampler rows per call (guided calls use 2 rows per image). repeat = caption-repeat K (0 = off): the sampler
    force-feeds every repeated caption block (the guidance null row gets the null caption in every block). thumb = thumbnail
    size T (0 = off): the sampler writes the TxT thumbnail first; return_thumbs=True -> (images, thumbs (N,T,T,3) uint8)."""
    lay = Layout(repeat, thumb)
    per = max(1, rows // (2 if cfg_w != 1.0 else 1))
    g = torch.Generator(device=dev).manual_seed(seed)
    out, ths = [], []
    for b in range(0, len(caps), per):
        pre, _ = encode_captions(caps[b:b + per], dev)
        with _autocast(dev):
            if lay.plain:
                x = sample_images(model, pre, cfg_w=cfg_w, generator=g, shared_noise=shared_noise); th = x[:, :0]
            elif not lay.thumb:
                x = sample_images_l(model, pre, lay, cfg_w=cfg_w, generator=g, shared_noise=shared_noise); th = x[:, :0]
            else:
                x, th = sample_images_l(model, pre, lay, cfg_w=cfg_w, generator=g, shared_noise=shared_noise, return_thumb=True)
        out.append(from_stream(x.clamp(0, 255).to("cpu", torch.uint8).numpy(), order).reshape(-1, 64, 64, 3))
        ths.append(th.clamp(0, 255).to("cpu", torch.uint8).numpy().reshape(len(pre), lay.thumb, lay.thumb, 3))
    imgs = np.concatenate(out) if out else np.zeros((0, 64, 64, 3), np.uint8)
    if not return_thumbs:
        return imgs
    T = lay.thumb
    return imgs, (np.concatenate(ths) if ths else np.zeros((0, T, T, 3), np.uint8))


def thumb_consistency(imgs, thumbs):
    """How closely each sampled 64x64 image matches its OWN sampled thumbnail: mean |thumbnail(image) - thumb| in byte levels,
    vs the same number against a shuffled other sample's thumbnail (baseline). None when there are no thumbnails."""
    if thumbs is None or len(thumbs) == 0 or thumbs.shape[1] == 0:
        return None
    T = thumbs.shape[1]
    own = thumbnail(np.asarray(imgs).reshape(len(imgs), -1), T).astype(np.int64)
    th = np.asarray(thumbs).reshape(len(thumbs), -1).astype(np.int64)
    mae = np.abs(own - th).mean(1)
    perm = np.roll(np.arange(len(th)), 1)                    # every image vs ANOTHER sample's thumbnail (derangement)
    base = np.abs(own - th[perm]).mean(1)
    return {"mae_own": float(mae.mean()), "mae_shuffled": float(base.mean()), "n": int(len(th))}


def _autocast(dev):
    return torch.autocast("cuda", dtype=torch.bfloat16) if dev.type == "cuda" else torch.autocast("cpu", enabled=False)


def build_x(caps, imgs_flat, dev, order="raster", repeat=0, thumb=0):
    """Teacher-forced input: caption prefix + the NATURAL images re-ordered into the model's stream order (+ the SAME caption
    block re-inserted every `repeat` stream rows when caption repeat is on; a swapped / null / shuffled caption is swapped in
    every block). thumb = T > 0: the REAL image's TxT thumbnail (area mean) sits between the caption block and the image."""
    pre, m = encode_captions(caps, dev)
    img = torch.as_tensor(to_stream(np.asarray(imgs_flat), order), device=dev).long()
    if thumb:
        th = torch.as_tensor(thumbnail(np.asarray(imgs_flat).reshape(len(caps), -1), thumb), device=dev).long()
        return Layout(0, thumb).build(pre, img, th), m
    if repeat:
        return Layout(repeat).build(pre, img), m
    return torch.cat([pre, img], 1), m


def _nll(model, x, m, bs, repeat, thumb=0):
    return eval_nll(model, x, m, bs) if not (repeat or thumb) else eval_nll_l(model, x, m, Layout(repeat, thumb), bs)


def _nll2(model, x, m, bs, repeat, thumb=0):
    """(picture nats = thumbnail + image, image-only nats, caption nats, caption bytes); thumbnail part is 0 without a thumbnail."""
    if not thumb:
        i, c, b = _nll(model, x, m, bs, repeat)
        return i, i, c, b
    i, t, c, b = eval_nll_parts(model, x, m, Layout(repeat, thumb), bs)
    return i + t, i, c, b


@torch.no_grad()
def info_gain(model, d: ShapesData, idx, dev, bs=8, seed=0, order="raster", repeat=0, thumb=0):
    """Paired teacher-forced NLL differences in bits/image (null - true, shuffled - true) + image bits/dim + caption bits/byte.
    Thumbnail models: gains are over thumbnail + image bytes (also *_image_only); bits/dim stays image bytes only."""
    rng = np.random.RandomState(seed)
    fac = d.factors[idx]
    caps = canon(fac)
    perm = rng.permutation(len(idx))
    for i in range(len(perm)):                                   # derangement-ish: avoid identical captions
        if caps[perm[i]] == caps[i]:
            j = (i + 1) % len(perm); perm[i], perm[j] = perm[j], perm[i]
    imgs = np.asarray(d.images[idx])
    res = {}
    with _autocast(dev):
        x, m = build_x(caps, imgs, dev, order, repeat, thumb); pt, nt, ct, cb = _nll2(model, x, m, bs, repeat, thumb)
        x, m = build_x([""] * len(idx), imgs, dev, order, repeat, thumb); pn, nn_, _, _ = _nll2(model, x, m, bs, repeat, thumb)
        x, m = build_x([caps[k] for k in perm], imgs, dev, order, repeat, thumb); ps, ns, _, _ = _nll2(model, x, m, bs, repeat, thumb)
    for name, other, base, suf in (("null", pn, pt, ""), ("shuffled", ps, pt, ""), ("null", nn_, nt, "_image_only"),
                                   ("shuffled", ns, nt, "_image_only")):
        if suf and not thumb:
            continue
        diff = (other - base).numpy() / LN2
        se = diff.std(ddof=1) / math.sqrt(len(diff)) if len(diff) > 1 else float("nan")
        res[f"gain_bits_{name}{suf}"] = float(diff.mean()); res[f"gain_bits_{name}{suf}_lo95"] = float(diff.mean() - 1.96 * se)
        res[f"gain_bits_{name}{suf}_hi95"] = float(diff.mean() + 1.96 * se)
    res["image_bits_per_dim"] = float(nt.sum() / (len(idx) * 12288) / LN2)
    if thumb:
        res["thumb_bits_per_byte"] = float((pt - nt).sum() / (len(idx) * 3 * thumb * thumb) / LN2)
    res["caption_bits_per_byte"] = float(ct.sum() / cb.sum().clamp_min(1) / LN2)
    res["n"] = int(len(idx))
    return res


PROBE_ATTRS = {"floor": 0, "wall": 1, "object": 2, "size": 3, "shape": 4}


def _swap_factor(f, attr, rng):
    """Return a copy of factor tuple f with only `attr` changed to a different caption word."""
    g = f.copy(); j = PROBE_ATTRS[attr]
    if attr == "size":                                       # 8 scales -> 4 words: move to a different word bin
        from shapes3d import SIZE_BIN
        cur = SIZE_BIN[f[3]]
        g[3] = int(rng.choice([s for s in range(8) if SIZE_BIN[s] != cur]))
    else:
        n = 4 if attr == "shape" else 10
        g[j] = (f[j] + int(rng.randint(1, n))) % n
    return g


@torch.no_grad()
def word_probe(model, d: ShapesData, idx, dev, bs=8, seed=0, order="raster", repeat=0, thumb=0):
    """Teacher-forced caption-word sensitivity: for each attribute, NLL(real image | caption with ONLY that word swapped)
    - NLL(real image | true canonical caption), in bits per image (paired; mean + 95% CI). ~0 bits = the model ignores
    that word. Images are real (val = seen combos). Thumbnail models: dbits = thumbnail + image bytes (the whole picture the model
    writes); dbits_image_only / dbits_thumb_only split it."""
    rng = np.random.RandomState(seed)
    fac = d.factors[idx].astype(np.int64)
    imgs = np.asarray(d.images[idx])
    with _autocast(dev):
        x, m = build_x(canon(fac), imgs, dev, order, repeat, thumb); base, base_i, _, _ = _nll2(model, x, m, bs, repeat, thumb)
        res = {"n": int(len(idx)), "base_bits_per_image": float(base.mean() / LN2)}
        if thumb:
            res["scored"] = "thumb+image"; res["base_bits_image_only"] = float(base_i.mean() / LN2)
        for attr in PROBE_ATTRS:
            sw = np.stack([_swap_factor(f, attr, rng) for f in fac])
            x, m = build_x(canon(sw), imgs, dev, order, repeat, thumb); o, o_i, _, _ = _nll2(model, x, m, bs, repeat, thumb)
            diff = (o - base).numpy() / LN2
            se = diff.std(ddof=1) / math.sqrt(len(diff)) if len(diff) > 1 else float("nan")
            res[attr] = {"dbits": float(diff.mean()), "lo95": float(diff.mean() - 1.96 * se), "hi95": float(diff.mean() + 1.96 * se),
                         "median": float(np.median(diff))}
            if thumb:
                di = (o_i - base_i).numpy() / LN2
                res[attr]["dbits_image_only"] = float(di.mean()); res[attr]["dbits_thumb_only"] = float(diff.mean() - di.mean())
    return res


def save_grid(imgs, caps, path, title, ncol=10, scale=2):
    from PIL import Image, ImageDraw
    S, P, TH = 64 * scale, 6, 34
    n = len(imgs); nrow = max(1, math.ceil(n / ncol))
    sheet = Image.new("RGB", (P + ncol * (S + P), 24 + nrow * (S + TH + P)), "white")
    d = ImageDraw.Draw(sheet); d.text((4, 4), title[:200], fill="black")
    for i, (im, c) in enumerate(zip(imgs, caps)):
        r, k = divmod(i, ncol); x0, y0 = P + k * (S + P), 24 + r * (S + TH + P)
        sheet.paste(Image.fromarray(im).resize((S, S), Image.Resampling.NEAREST), (x0, y0))
        words, lines, cur = c.split(), [], ""
        for w in words:
            if len(cur) + len(w) + 1 > S // 6:
                lines.append(cur); cur = w
            else:
                cur = (cur + " " + w).strip()
        lines.append(cur)
        d.text((x0, y0 + S + 1), "\n".join(lines[:3]), fill="black")
    sheet.save(path)


def save_thumb_grid(imgs, thumbs, caps, path, title, ncol=8, scale=2):
    """Pairs: the sampled TxT thumbnail (upscaled, nearest) next to the full 64x64 image the model then drew."""
    from PIL import Image, ImageDraw
    S, P, TH = 64 * scale, 6, 34
    n = len(imgs); nrow = max(1, math.ceil(n / ncol)); W = 2 * S + 2
    sheet = Image.new("RGB", (P + ncol * (W + P), 24 + nrow * (S + TH + P)), "white")
    d = ImageDraw.Draw(sheet); d.text((4, 4), title[:200], fill="black")
    for i, (im, th, c) in enumerate(zip(imgs, thumbs, caps)):
        r, k = divmod(i, ncol); x0, y0 = P + k * (W + P), 24 + r * (S + TH + P)
        sheet.paste(Image.fromarray(np.asarray(th, np.uint8)).resize((S, S), Image.Resampling.NEAREST), (x0, y0))
        sheet.paste(Image.fromarray(im).resize((S, S), Image.Resampling.NEAREST), (x0 + S + 2, y0))
        d.text((x0, y0 + S + 1), c[:2 * S // 6] + "\n" + c[2 * S // 6:4 * S // 6], fill="black")
    sheet.save(path)


def pick(d: ShapesData, split, n, seed):
    ids = d.splits[split]
    if len(ids) == 0:
        return ids
    return np.sort(np.random.RandomState(seed).choice(ids, min(n, len(ids)), replace=False))


def hue_acc(sc):
    return float(np.mean([sc["floor"], sc["wall"], sc["object"]]))


@torch.no_grad()
def final_eval(model, d: ShapesData, out: Path, dev, judge, n=200, cfgs=(1.0, 2.0, 3.0, 4.0), rows=256, n_info=256, seed=0,
               log=print, swaps=None, swap_seeds=2, order="raster", repeat=0, thumb=0):
    out = Path(out); out.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    tiers = {t: pick(d, s, n, seed + k) for k, (t, s) in enumerate((("unseen_pair", "heldout_pair"),
                                                                     ("unseen_triple", "heldout_triple"), ("seen", "val")))}
    tiers = {t: v for t, v in tiers.items() if len(v)}
    rep = {"order": order, "caption_repeat": int(repeat or 0), "thumb": int(thumb or 0), "n_per_tier": n, "cfgs": list(cfgs), "chance": {"colour": 0.1, "shape": 0.25, "scale_word": 0.25}, "sweep": {}}
    all_tgt = np.concatenate([d.factors[v] for v in tiers.values()])
    bounds = np.cumsum([0] + [len(v) for v in tiers.values()])
    all_caps = canon(all_tgt)
    for w in cfgs:                      # all tiers in one batched generation per guidance strength
        imgs_all, ths_all = generate(model, all_caps, w, rows, dev, seed=1000 + int(w * 10), order=order, repeat=repeat, thumb=thumb,
                                     return_thumbs=True)
        pred_all = predict(judge, imgs_all)
        rep["sweep"][f"cfg{w:g}"] = {}
        for k, t in enumerate(tiers):
            sl = slice(bounds[k], bounds[k + 1])
            tgt, imgs, pred, caps = all_tgt[sl], imgs_all[sl], pred_all[sl], all_caps[sl]
            sc = score(pred, tgt)
            perm = np.random.RandomState(7).permutation(len(tgt))
            sc["shuffle_control"] = score(pred, tgt[perm])
            sc["hue_acc"] = hue_acc(sc); sc["shuffle_control"]["hue_acc"] = hue_acc(sc["shuffle_control"])
            tc = thumb_consistency(imgs, ths_all[sl]) if thumb else None
            if tc:
                sc["thumb_consistency"] = tc
            rep["sweep"][f"cfg{w:g}"][t] = sc
            np.savez_compressed(out / f"samples-cfg{w:g}-{t}.npz", images=imgs, captions=np.array(caps), factors=tgt, order=np.array(order),
                                caption_repeat=np.array(int(repeat or 0)), thumb=np.array(int(thumb or 0)), thumbs=ths_all[sl])
            if thumb:
                save_thumb_grid(imgs[:24], ths_all[sl][:24], caps[:24], out / f"thumbs-cfg{w:g}-{t}.png",
                                f"cfg {w:g} {t}: {thumb}x{thumb} thumbnail written first (left) -> full image (right); "
                                f"image vs own thumb MAE {tc['mae_own']:.1f} (vs other sample's {tc['mae_shuffled']:.1f})")
            save_grid(imgs[:40], caps[:40], out / f"grid-cfg{w:g}-{t}.png",
                      f"cfg {w:g} {t}: all4={sc['all4']:.2f} obj={sc['object']:.2f} shape={sc['shape']:.2f} (shuffled all4={sc['shuffle_control']['all4']:.2f})")
            log(f"final cfg{w:g} {t}: all4={sc['all4']:.3f} hue={sc['hue_acc']:.3f} shape={sc['shape']:.3f} "
                f"shuffle all4={sc['shuffle_control']['all4']:.3f} ({time.time() - t0:.0f}s)")
    best = max(cfgs, key=lambda w: rep["sweep"][f"cfg{w:g}"].get("unseen_pair", {}).get("all4", 0)
               + rep["sweep"][f"cfg{w:g}"].get("unseen_triple", {}).get("all4", 0))
    rep["best_cfg"] = best
    # null-caption control: unconditional samples scored against held-out targets
    idx = tiers.get("unseen_pair", next(iter(tiers.values())))
    imgs = generate(model, [""] * len(idx), 1.0, rows, dev, seed=99, order=order, repeat=repeat, thumb=thumb)
    sc = score(predict(judge, imgs), d.factors[idx]); sc["hue_acc"] = hue_acc(sc)
    rep["null_caption_control"] = sc
    save_grid(imgs[:20], ["(empty caption)"] * min(20, len(imgs)), out / "grid-null-caption.png", "empty caption (unconditional)")
    # teacher-forced information gain
    ig = {}
    for t, s in (("unseen", "heldout_pair"), ("seen", "val")):
        sel = pick(d, s, n_info // 2, seed + 11)
        if len(sel):
            ig[t] = info_gain(model, d, sel, dev, order=order, repeat=repeat, thumb=thumb)
    rep["info_gain"] = ig
    sel = pick(d, "val", max(16, n_info // 2), seed + 21)          # caption-word sensitivity on real images (seen combos)
    if len(sel):
        rep["word_probe"] = word_probe(model, d, sel, dev, order=order, repeat=repeat, thumb=thumb)
        log("final word probe (bits/image): " + ", ".join(f"{k}={rep['word_probe'][k]['dbits']:.1f}" for k in PROBE_ATTRS))
    # word-swap grids at the best guidance; one call per seed, every byte uses the same random draw in all rows
    names = [k for k in WORD_SWAPS if not swaps or k in swaps]
    fs_all = [f for k in names for f in WORD_SWAPS[k]]
    caps_all = canon(fs_all)
    rep["word_swaps"] = {}
    for sd in range(swap_seeds):
        imgs_all, ths_all = generate(model, caps_all, best, rows, dev, seed=500 + sd, shared_noise=True, order=order, repeat=repeat,
                                     thumb=thumb, return_thumbs=True)
        pred_all = predict(judge, imgs_all)
        o = 0
        for name in names:
            fs = np.array(WORD_SWAPS[name]); sl = slice(o, o + len(fs)); o += len(fs)
            sc = score(pred_all[sl], fs)
            rep["word_swaps"].setdefault(name, []).append({"seed": sd, **sc})
            np.savez_compressed(out / f"swap-{name}-s{sd}.npz", images=imgs_all[sl], captions=np.array(caps_all[sl]), factors=fs,
                                order=np.array(order), caption_repeat=np.array(int(repeat or 0)), thumb=np.array(int(thumb or 0)),
                                thumbs=ths_all[sl])
            save_grid(imgs_all[sl], caps_all[sl], out / f"swap-{name}-s{sd}.png",
                      f"word swap {name} cfg {best:g} seed {sd} (same noise per column)", ncol=len(fs))
    rep["seconds"] = round(time.time() - t0, 1)
    (out / "final-eval.json").write_text(json.dumps(rep, indent=1) + "\n")
    return rep


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("snapshot"); ap.add_argument("--data", required=True); ap.add_argument("--out", required=True)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--n", type=int, default=200); ap.add_argument("--cfgs", type=float, nargs="*", default=[1, 2, 3, 4])
    ap.add_argument("--rows", type=int, default=256); ap.add_argument("--n-info", type=int, default=256)
    ap.add_argument("--swaps", nargs="*"); ap.add_argument("--swap-seeds", type=int, default=2)
    a = ap.parse_args()
    dev = torch.device(a.device)
    ck = torch.load(a.snapshot, map_location="cpu", weights_only=False)
    s = ck["settings_t2i"]
    rk = int(s.get("caption_repeat", 0) or 0); tk = int(s.get("thumb", 0) or 0)
    m = make_model_l(s["d_model"], s["n_layers"], s["n_heads"], s["pos"], Layout(rk, tk))
    m.load_state_dict({k: v.float() for k, v in ck["model"].items()}); m.to(dev).eval()
    rep = final_eval(m, ShapesData(Path(a.data)), Path(a.out), dev, load_judge(device=dev), a.n, tuple(a.cfgs), a.rows, a.n_info,
                     swaps=a.swaps, swap_seeds=a.swap_seeds, order=s.get("order", "raster"), repeat=rk, thumb=tk)
    print(json.dumps({k: v for k, v in rep.items() if k in ("order", "caption_repeat", "thumb", "best_cfg", "info_gain", "null_caption_control")}, indent=1))


if __name__ == "__main__":
    main()
