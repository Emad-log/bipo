#!/usr/bin/env python3
"""COCO evaluation for the byte-level text-to-image model (2026-10-09). No exact judge on real photos, so: CLIP + controls.

Every model number has a reference computed the same way on REAL 64x64 center crops (ceiling) and a chance / shuffled floor.
  * CLIP R@1 (32-way caption retrieval): image vs its own caption + 31 other prompts' captions (CLIP ViT-B/32, openai weights,
    64 -> 224 bicubic). Chance 1/32.
  * Caption-shuffle control: the same R@1 scored against ANOTHER prompt's caption (must be ~chance: it reads the words,
    it does not draw one favourite picture). Null-caption control in the final eval.
  * CLIP score (cosine x 100).
  * Colour accuracy: prompts "a <colour> <object> ...": CLIP zero-shot over 10 colours with the object fixed (chance 0.10);
    seen pairs and the 4 HELD-OUT pairs (never in training: green bus, blue train, white horse, red truck).
  * Object accuracy: test captions naming exactly one of 31 COCO classes; CLIP zero-shot over the 31 (top-1 / top-5).
  * Word-swap probe (teacher-forced, bits/image): NLL(real image | caption with ONE colour word / ONE object noun swapped)
    - NLL(real image | true caption), over thumbnail + image bytes (+ image-only split).
  * Info gain (null / shuffled caption vs true, bits/image), image bits/dim on val.
  * Thumbnail consistency: |thumbnail(sampled image) - sampled thumbnail| (byte levels) vs another sample's thumbnail.
  * FID at 64x64 (pytorch-fid InceptionV3, 2048-d) vs real test crops, plus a real-vs-real (train vs test) floor.
  * Memorisation: nearest training image (CLIP image embedding) for generated samples vs the same for real test images.
Standalone: python evaluation/coco_eval.py EMA.pt --data DIR --out DIR [--n 200] [--cfgs 1 2 3 4]
            python evaluation/coco_eval.py --warm            # download / load CLIP + Inception weights (setup)
            python evaluation/coco_eval.py --reference --data DIR --out DIR   # real-photo reference scores only
"""
from __future__ import annotations
import argparse, json, math, re, sys, time
from pathlib import Path
import numpy as np
import os as _os
RES = int(_os.environ.get("BYTE_RES", "64"))   # 2026-10-14 image side (see t2i_core.RES)
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
for p in ("model", "data", "evaluation"):
    sys.path.insert(0, str(ROOT / p))

import t2i_eval as TE  # noqa: E402  (generate / build_x / _nll2 / grids / thumb_consistency are dataset-agnostic)
from coco64 import CocoData, HIDDEN_PAIRS  # noqa: E402

LN2 = math.log(2)
COLOURS = ["red", "orange", "yellow", "green", "blue", "purple", "pink", "brown", "black", "white"]
OBJECTS = ["dog", "cat", "horse", "sheep", "cow", "elephant", "bear", "zebra", "giraffe", "bird", "bus", "train", "truck",
           "car", "boat", "airplane", "motorcycle", "bicycle", "pizza", "cake", "banana", "clock", "toilet", "umbrella", "kite",
           "bed", "couch", "surfboard", "skateboard", "fire hydrant", "stop sign"]
OBJ_SYN = {"airplane": ["airplane", "plane", "jet"], "bicycle": ["bicycle", "bike"], "motorcycle": ["motorcycle", "motorbike"],
           "couch": ["couch", "sofa"]}
SEEN_PAIRS = [("red", "bus"), ("yellow", "bus"), ("blue", "bus"), ("white", "bus"), ("red", "train"), ("yellow", "train"),
              ("brown", "dog"), ("black", "dog"), ("black", "cat"), ("white", "cat"), ("brown", "horse"), ("white", "truck")]
SCENE = {"bus": "on a city street", "train": "on the tracks", "truck": "parked on the street", "dog": "lying on the grass",
         "cat": "sitting on a bed", "horse": "standing in a field", "car": "parked on the street", "boat": "on the water"}
WORD_SWAPS = {   # same noise, one word changed (final eval, 2 seeds)
    "colour_bus": [f"a {c} bus on a city street" for c in COLOURS],
    "object_field": [f"a {o} standing in a grassy field" for o in ("giraffe", "zebra", "elephant", "bear", "horse", "cow", "sheep", "dog")],
    "scenes": ["a pizza on a plate", "a train on the tracks", "a surfer riding a wave", "a skier on a snowy hill", "a red stop sign",
               "a plate of food with broccoli", "a cat sleeping on a bed", "kites flying in the blue sky", "a living room with a couch",
               "a boat on the ocean at sunset", "a bathroom with a white toilet", "a plane flying in the sky", "a clock tower in a city",
               "a giraffe eating leaves from a tree", "a bowl of fruit with bananas", "a tennis player on a court"],
}
HIDDEN_PROMPTS = [f"a {c} {o} {SCENE.get(o, '')}".strip() for c, o in HIDDEN_PAIRS]


def pair_prompt(c, o):
    return f"a {c} {o} {SCENE.get(o, '')}".strip()


def _wre(w):
    return re.compile(r"\b" + w + r"(s|es)?\b")


COL_RE = {c: _wre(c) for c in COLOURS}
OBJ_RE = {o: re.compile(r"\b(" + "|".join(OBJ_SYN.get(o, [o])) + r")(s|es)?\b") for o in OBJECTS}


def objects_in(cap):
    lc = cap.lower()
    return [o for o in OBJECTS if OBJ_RE[o].search(lc)]


def colours_in(cap):
    lc = cap.lower()
    return [c for c in COLOURS if re.search(r"\b" + c + r"\b", lc)]


def _autocast(dev):
    return torch.autocast("cuda", dtype=torch.bfloat16) if dev.type == "cuda" else torch.autocast("cpu", enabled=False)


# ------------------------------------------------------------------ CLIP

def _sq(imgs):
    """(n, S, S, 3) or (n, S*S*3) uint8 -> (n, S, S, 3); S inferred (2026-10-14: 64 and 128 images can be scored in one process)."""
    a = np.asarray(imgs, np.uint8)
    if a.ndim == 4:
        return a
    side = int(round((a.shape[1] / 3) ** 0.5)); return a.reshape(len(a), side, side, 3)

class Clip:
    MEAN = (0.48145466, 0.4578275, 0.40821073)
    STD = (0.26862954, 0.26130258, 0.27577711)

    def __init__(self, dev, name="ViT-B-32-quickgelu", pretrained="openai"):
        import open_clip
        self.dev = torch.device(dev)
        self.model, _, _ = open_clip.create_model_and_transforms(name, pretrained=pretrained, device=self.dev)
        self.model.eval()
        self.tok = open_clip.get_tokenizer(name)
        self.mean = torch.tensor(self.MEAN, device=self.dev).view(1, 3, 1, 1)
        self.std = torch.tensor(self.STD, device=self.dev).view(1, 3, 1, 1)
        self._tcache = {}

    @torch.no_grad()
    def images(self, imgs, bs=256):
        imgs = _sq(imgs)
        out = []
        for b in range(0, len(imgs), bs):
            x = torch.as_tensor(imgs[b:b + bs], device=self.dev).permute(0, 3, 1, 2).float() / 255.0
            x = F.interpolate(x, size=224, mode="bicubic", align_corners=False).clamp(0, 1)
            e = self.model.encode_image((x - self.mean) / self.std).float()
            out.append(F.normalize(e, dim=-1).cpu())
        return torch.cat(out) if out else torch.zeros(0, 512)

    @torch.no_grad()
    def texts(self, caps, bs=256):
        caps = list(caps)
        miss = [c for c in dict.fromkeys(caps) if c not in self._tcache]
        for b in range(0, len(miss), bs):
            e = self.model.encode_text(self.tok(miss[b:b + bs]).to(self.dev)).float()
            for c, v in zip(miss[b:b + bs], F.normalize(e, dim=-1).cpu()):
                self._tcache[c] = v
        return torch.stack([self._tcache[c] for c in caps]) if caps else torch.zeros(0, 512)


def retrieval(img_e, txt_e, k=32, seed=0, target=None):
    """32-way caption retrieval. img_e (n,d), txt_e (n,d) = the n prompts' captions (distinct images). For image i the
    candidates are caption target[i] (default i) + up to k-1 random OTHER prompts' captions. Returns R@1, R@5, mean rank."""
    n = len(img_e)
    if n < 2:
        return {"r1": None, "n": n}
    target = np.arange(n) if target is None else np.asarray(target)
    rng = np.random.RandomState(seed)
    sims = (img_e @ txt_e.T).numpy()
    r1 = r5 = 0; ranks = []
    for i in range(n):
        others = np.array([j for j in range(n) if j != target[i]])
        d = rng.choice(others, min(k - 1, len(others)), replace=False)
        rank = int((sims[i, d] > sims[i, target[i]]).sum()) + 1
        r1 += rank == 1; r5 += rank <= 5; ranks.append(rank)
    kk = min(k, n)
    return {"r1": r1 / n, "r5": r5 / n, "mean_rank": float(np.mean(ranks)), "k": kk, "chance_r1": 1.0 / kk, "n": n}


def derange(n, seed=7):
    if n < 2:
        return np.arange(n)
    p = np.random.RandomState(seed).permutation(n)
    for i in range(n):
        if p[i] == i:
            j = (i + 1) % n; p[i], p[j] = p[j], p[i]
    return p


def caption_scores(clip, imgs, caps, seed=0):
    """R@1 vs own caption, shuffle control (vs another prompt's caption), CLIP score."""
    ie, te = clip.images(imgs), clip.texts(caps)
    r = retrieval(ie, te, seed=seed)
    sh = retrieval(ie, te, seed=seed, target=derange(len(caps)))
    cs = float((ie * te).sum(1).mean() * 100) if len(caps) else None
    return {**r, "clip_score": cs, "shuffle_r1": sh["r1"], "shuffle_r5": sh.get("r5")}


def colour_acc(clip, imgs, pairs):
    """pairs: list of (colour, object) intended per image -> fraction whose CLIP-argmax colour (10-way, object fixed) is right."""
    if not len(pairs):
        return {"acc": None, "n": 0}
    ie = clip.images(imgs)
    hits = []
    for e, (c, o) in zip(ie, pairs):
        te = clip.texts([f"a photo of a {cc} {o}" for cc in COLOURS])
        hits.append(COLOURS[int((te @ e).argmax())] == c)
    return {"acc": float(np.mean(hits)), "n": len(hits), "chance": 1 / len(COLOURS)}


def object_acc(clip, imgs, objs):
    if not len(objs):
        return {"top1": None, "n": 0}
    ie = clip.images(imgs)
    te = clip.texts([f"a photo of a {o}" for o in OBJECTS])
    s = (ie @ te.T).numpy()
    tgt = np.array([OBJECTS.index(o) for o in objs])
    order = np.argsort(-s, 1)
    top1 = float((order[:, 0] == tgt).mean()); top5 = float((order[:, :5] == tgt[:, None]).any(1).mean())
    return {"top1": top1, "top5": top5, "n": len(objs), "chance_top1": 1 / len(OBJECTS), "chance_top5": 5 / len(OBJECTS)}


# ------------------------------------------------------------------ FID
_INC = {}


def inception(dev):
    if "m" not in _INC:
        from pytorch_fid.inception import InceptionV3
        _INC["m"] = InceptionV3([InceptionV3.BLOCK_INDEX_BY_DIM[2048]]).to(dev).eval()
    return _INC["m"]


@torch.no_grad()
def inception_feats(imgs, dev, bs=200):
    m = inception(dev)
    imgs = _sq(imgs)
    out = []
    for b in range(0, len(imgs), bs):
        x = torch.as_tensor(imgs[b:b + bs], device=dev).permute(0, 3, 1, 2).float() / 255.0
        out.append(m(x)[0].squeeze(-1).squeeze(-1).double().cpu().numpy())
    return np.concatenate(out)


def frechet(mu1, s1, mu2, s2, eps=1e-6):
    """Frechet distance between two Gaussians (same formula as pytorch-fid; own copy because newer scipy dropped sqrtm(disp=))."""
    from scipy import linalg
    covmean = linalg.sqrtm(s1.dot(s2))
    if isinstance(covmean, tuple):
        covmean = covmean[0]
    if not np.isfinite(covmean).all():
        off = np.eye(s1.shape[0]) * eps
        covmean = linalg.sqrtm((s1 + off).dot(s2 + off))
        covmean = covmean[0] if isinstance(covmean, tuple) else covmean
    covmean = np.real(covmean)
    d = mu1 - mu2
    return float(d.dot(d) + np.trace(s1) + np.trace(s2) - 2 * np.trace(covmean))


def fid_from_feats(a, b):
    return frechet(a.mean(0), np.cov(a, rowvar=False), b.mean(0), np.cov(b, rowvar=False))


# ------------------------------------------------------------------ teacher-forced
def _nll2(model, caps, imgs_flat, dev, bs, thumb):
    x, m = TE.build_x(caps, imgs_flat, dev, "raster", 0, thumb)
    return TE._nll2(model, x, m, bs, 0, thumb)


def _paired(diff):
    diff = np.asarray(diff, np.float64)
    se = diff.std(ddof=1) / math.sqrt(len(diff)) if len(diff) > 1 else float("nan")
    return {"dbits": float(diff.mean()), "lo95": float(diff.mean() - 1.96 * se), "hi95": float(diff.mean() + 1.96 * se),
            "median": float(np.median(diff)), "n": int(len(diff))}


@torch.no_grad()
def info_gain(model, d: CocoData, idx, dev, bs=8, thumb=8, seed=0):
    caps = [d.val_caption(i) for i in idx]
    imgs = d.val64(idx)
    perm = derange(len(idx), seed + 3)
    with _autocast(dev):
        pt, nt, ct, cb = _nll2(model, caps, imgs, dev, bs, thumb)
        pn, nn_, _, _ = _nll2(model, [""] * len(idx), imgs, dev, bs, thumb)
        ps, ns, _, _ = _nll2(model, [caps[k] for k in perm], imgs, dev, bs, thumb)
    res = {}
    for name, other, base, suf in (("null", pn, pt, ""), ("shuffled", ps, pt, ""), ("null", nn_, nt, "_image_only"),
                                   ("shuffled", ns, nt, "_image_only")):
        p = _paired((other - base).numpy() / LN2)
        res[f"gain_bits_{name}{suf}"] = p["dbits"]; res[f"gain_bits_{name}{suf}_lo95"] = p["lo95"]
    res["image_bits_per_dim"] = float(nt.sum() / (len(idx) * RES * RES * 3) / LN2)
    if thumb:
        res["thumb_bits_per_byte"] = float((pt - nt).sum() / (len(idx) * 3 * thumb * thumb) / LN2)
    res["caption_bits_per_byte"] = float(ct.sum() / cb.sum().clamp_min(1) / LN2)
    res["n"] = int(len(idx))
    return res


def _swap_word(cap, kind, rng):
    """Swap ONE colour word (kind=colour) or ONE object noun (kind=object) for another of the same kind; None if none present."""
    lc = cap.lower()
    if kind == "colour":
        cs = [c for c in COLOURS if re.search(r"\b" + c + r"\b", lc)]
        if not cs:
            return None
        c = cs[0]; new = rng.choice([x for x in COLOURS if x not in cs])
        m = re.search(r"\b" + c + r"\b", lc)
        return cap[:m.start()] + new + cap[m.end():]
    objs = objects_in(cap)
    if not objs:
        return None
    o = objs[0]; m = OBJ_RE[o].search(lc)
    new = rng.choice([x for x in OBJECTS if x not in objs])
    out = cap[:m.start()] + new + (m.group(2) or "") + cap[m.end():]
    return out if len(out.encode()) <= 128 else None


@torch.no_grad()
def word_probe(model, d: CocoData, idx, dev, bs=8, thumb=8, n_max=128, seed=0):
    """Teacher-forced: for real val images whose captions contain a colour word / an object noun, NLL with that ONE word
    swapped minus NLL with the true caption (bits/image, thumbnail + image; + image-only split)."""
    rng = np.random.RandomState(seed)
    res = {}
    for kind in ("colour", "object"):
        rows = []
        for i in idx:
            for c in d.cap_val[int(i)]:
                s = _swap_word(c, kind, rng)
                if s is not None:
                    rows.append((int(i), c, s)); break
            if len(rows) >= n_max:
                break
        if len(rows) < 4:
            res[kind] = {"dbits": None, "n": len(rows)}; continue
        ii = [r[0] for r in rows]; imgs = d.val64(ii)
        with _autocast(dev):
            b, bi, _, _ = _nll2(model, [r[1] for r in rows], imgs, dev, bs, thumb)
            o, oi, _, _ = _nll2(model, [r[2] for r in rows], imgs, dev, bs, thumb)
        res[kind] = _paired((o - b).numpy() / LN2)
        if thumb:
            res[kind]["dbits_image_only"] = float(((oi - bi).numpy() / LN2).mean())
            res[kind]["dbits_thumb_only"] = res[kind]["dbits"] - res[kind]["dbits_image_only"]
        res[kind]["example"] = [rows[0][1], rows[0][2]]
    res["scored"] = "thumb+image" if thumb else "image"
    return res


# ------------------------------------------------------------------ prompt sets
def eval_prompts(d: CocoData, n_val=96, seed=5):
    """Per-eval prompt set: colour row (10 colours of 'bus', green = held out), the 4 held-out pair prompts, n_val val captions."""
    vm = d.splits["val_monitor"]
    sel = np.sort(np.random.RandomState(seed).choice(vm, min(n_val, len(vm)), replace=False))
    row = WORD_SWAPS["colour_bus"]
    return {"caps": row + HIDDEN_PROMPTS + [d.val_caption(i) for i in sel], "n_row": len(row), "n_hidden": len(HIDDEN_PROMPTS),
            "val_idx": sel}


def object_prompts(d: CocoData, idx, per=4, seed=11):
    """Test captions that name exactly one class -> up to `per` per class: (val index, caption, class)."""
    rng = np.random.RandomState(seed)
    by = {}
    for i in idx:
        for c in d.cap_val[int(i)]:
            o = objects_in(c)
            if len(o) == 1:
                by.setdefault(o[0], []).append((int(i), c, o[0])); break
    out = []
    for o in OBJECTS:
        lst = by.get(o, [])
        if lst:
            for k in rng.choice(len(lst), min(per, len(lst)), replace=False):
                out.append(lst[k])
    return out


def colour_prompt_set(per_seen=4, per_hidden=12):
    seen = [(c, o) for c, o in SEEN_PAIRS for _ in range(per_seen)]
    hid = [(c, o) for c, o in HIDDEN_PAIRS for _ in range(per_hidden)]
    return seen, hid


# ------------------------------------------------------------------ reference scores on real photos
@torch.no_grad()
def reference(d: CocoData, clip: Clip, dev, n=1000, seed=0, fid=True):
    """Real 64x64 test crops scored exactly like samples: the ceiling for R@1 / CLIP score / colour / object accuracy."""
    t = time.time()
    te = d.splits["test"]
    sel = np.sort(np.random.RandomState(seed).choice(te, min(n, len(te)), replace=False))
    imgs = d.val64(sel); caps = [d.val_caption(i) for i in sel]
    out = {"n": int(len(sel)), "caption": caption_scores(clip, imgs, caps)}
    op = object_prompts(d, te)
    out["object"] = object_acc(clip, d.val64([r[0] for r in op]), [r[2] for r in op])
    rows = []                                  # real test images whose caption says "<colour> ... <object>" (colour within 2 words)
    for i in te:
        for c in d.cap_val[int(i)]:
            lc = c.lower(); hit = None
            for o in OBJECTS:
                for col in COLOURS:
                    if re.search(r"\b" + col + r"\b(\s+\w+){0,2}\s+(" + "|".join(OBJ_SYN.get(o, [o])) + r")s?\b", lc):
                        hit = (col, o); break
                if hit:
                    break
            if hit:
                rows.append((int(i), hit)); break
    out["colour"] = colour_acc(clip, d.val64([r[0] for r in rows]), [r[1] for r in rows])
    if fid:
        try:
            tr = d.splits["train"]
            ts = np.sort(np.random.RandomState(seed + 1).choice(tr, min(2000, len(tr)), replace=False))
            fr = inception_feats(d.val64(te), dev); ft = inception_feats(d.train64(ts), dev)
            out["fid_real_train2k_vs_test"] = fid_from_feats(ft, fr)
        except Exception as exc:
            out["fid_error"] = str(exc)[:300]
    out["seconds"] = round(time.time() - t, 1)
    return out


# ------------------------------------------------------------------ memorisation
@torch.no_grad()
def train_embeddings(clip, d: CocoData, limit=0, bs=1024):
    """CLIP image embeddings of the training center crops (computed once per final eval)."""
    tr = d.splits["train"]
    if limit:
        tr = tr[:limit]
    return tr, torch.cat([clip.images(d.train64(tr[b:b + bs])) for b in range(0, len(tr), bs)])


@torch.no_grad()
def nearest_train(clip, tr_idx, tr_emb, query_imgs):
    """Max CLIP-image cosine to any training crop, per query image; returns (sims, train indices)."""
    q = clip.images(query_imgs)
    v, k = (q @ tr_emb.T).max(1)
    return v.numpy(), np.asarray(tr_idx)[k.numpy()]


def save_nn_grid(gen, d, nn_idx, sims, caps, path, title):
    from PIL import Image, ImageDraw
    n = len(gen); S = 128; P = 6; W = 2 * S + 2
    ncol = 4; nrow = math.ceil(n / ncol)
    sheet = Image.new("RGB", (P + ncol * (W + P), 24 + nrow * (S + 30 + P)), "white"); dr = ImageDraw.Draw(sheet)
    dr.text((4, 4), title[:200], fill="black")
    tr = d.train64(nn_idx).reshape(-1, RES, RES, 3)
    for i in range(n):
        r, k = divmod(i, ncol); x0, y0 = P + k * (W + P), 24 + r * (S + 30 + P)
        sheet.paste(Image.fromarray(np.asarray(gen[i], np.uint8)).resize((S, S), Image.Resampling.NEAREST), (x0, y0))
        sheet.paste(Image.fromarray(tr[i]).resize((S, S), Image.Resampling.NEAREST), (x0 + S + 2, y0))
        dr.text((x0, y0 + S + 1), f"sim {sims[i]:.3f} | {caps[i][:40]}", fill="black")
    sheet.save(path)


# ------------------------------------------------------------------ final eval
def _save(out, name, imgs, caps, ths, thumb, extra=None):
    np.savez_compressed(out / f"{name}.npz", images=imgs, captions=np.array(caps), order=np.array("raster"),
                        caption_repeat=np.array(0), thumb=np.array(thumb), thumbs=ths, **(extra or {}))


@torch.no_grad()
def final_eval(model, d: CocoData, out: Path, dev, clip: Clip, n=200, cfgs=(1.0, 2.0, 3.0, 4.0), rows=256, n_info=256,
               n_fid=1000, n_null=100, nn_limit=0, swap_seeds=2, thumb=8, log=print, ref=None, seed=0, object_per=4,
               colour_per=(4, 12), ref_n=1000):
    out = Path(out); out.mkdir(parents=True, exist_ok=True)
    t0 = time.time(); rep = {"n": n, "cfgs": list(cfgs), "thumb": thumb}
    te = d.splits["test"]
    sel = np.sort(np.random.RandomState(seed).choice(te, min(max(n, n_fid), len(te)), replace=False))
    sweep_idx = sel[:n]
    caps = [d.val_caption(i) for i in sweep_idx]
    rep["reference_real"] = ref if ref is not None else reference(d, clip, dev, n=ref_n)
    log(f"final: reference {json.dumps(rep['reference_real'])[:400]}")
    rep["sweep"] = {}
    gens = {}
    for cw in cfgs:
        ts = time.time()
        imgs, ths = TE.generate(model, caps, cw, rows, dev, seed=100 + int(cw * 10), thumb=thumb, return_thumbs=True)
        sc = caption_scores(clip, imgs, caps)
        sc["thumb_consistency"] = TE.thumb_consistency(imgs, ths); sc["seconds"] = round(time.time() - ts, 1)
        rep["sweep"][f"cfg{cw:g}"] = sc; gens[cw] = (imgs, ths)
        _save(out, f"samples-cfg{cw:g}-test", imgs, caps, ths, thumb)
        TE.save_grid(imgs[:60], caps[:60], out / f"grid-cfg{cw:g}-test.png",
                     f"COCO test captions (unseen images), cfg {cw:g}: R@1 {sc['r1']:.3f} (chance {sc['chance_r1']:.3f}, real "
                     f"{rep['reference_real']['caption']['r1']:.3f}) shuffle {sc['shuffle_r1']:.3f}")
        TE.save_thumb_grid(imgs[:24], ths[:24], caps[:24], out / f"thumbs-cfg{cw:g}-test.png", f"cfg {cw:g}: sketch -> image")
        log(f"final: cfg {cw:g} {json.dumps(sc)}")
    best = max(cfgs, key=lambda c: (rep["sweep"][f"cfg{c:g}"]["r1"] or 0))
    rep["best_cfg"] = best
    # null-caption control at best cfg (the intended caption is scored, the model never saw it)
    nn_caps = caps[:n_null]
    imgs0 = TE.generate(model, [""] * len(nn_caps), best, rows, dev, seed=900, thumb=thumb)
    rep["null_caption_control"] = caption_scores(clip, imgs0, nn_caps)
    # colour: seen pairs + held-out pairs
    seen, hid = colour_prompt_set(*colour_per)
    ph = colour_per[1]
    pc = [pair_prompt(c, o) for c, o in seen + hid]
    imgs, ths = TE.generate(model, pc, best, rows, dev, seed=300, thumb=thumb, return_thumbs=True)
    rep["colour_seen"] = colour_acc(clip, imgs[:len(seen)], seen)
    rep["colour_heldout"] = colour_acc(clip, imgs[len(seen):], hid)
    rep["colour_heldout_per_pair"] = {f"{c} {o}": colour_acc(clip, imgs[len(seen) + k * ph:len(seen) + (k + 1) * ph], hid[k * ph:(k + 1) * ph])["acc"]
                                      for k, (c, o) in enumerate(HIDDEN_PAIRS)}
    _save(out, "samples-colour", imgs, pc, ths, thumb)
    TE.save_grid(imgs, pc, out / "grid-colour-seen-and-heldout.png",
                 f"cfg {best:g}: colour+object; last {len(hid)} = HELD-OUT pairs (never in training). seen acc {rep['colour_seen']['acc']:.2f}, "
                 f"held-out {rep['colour_heldout']['acc']:.2f} (chance 0.10)", ncol=12)
    # object
    op = object_prompts(d, te, per=object_per)
    imgs, ths = TE.generate(model, [r[1] for r in op], best, rows, dev, seed=400, thumb=thumb, return_thumbs=True)
    rep["object"] = object_acc(clip, imgs, [r[2] for r in op])
    _save(out, "samples-object", imgs, [r[1] for r in op], ths, thumb)
    TE.save_grid(imgs[:80], [r[1] for r in op][:80], out / "grid-object.png",
                 f"cfg {best:g}: one-class captions; CLIP top1 {rep['object']['top1']:.2f} top5 {rep['object']['top5']:.2f} "
                 f"(real {rep['reference_real']['object'].get('top5')})")
    log(f"final: colour seen {rep['colour_seen']} held-out {rep['colour_heldout']} object {rep['object']}")
    # word-swap grids (shared noise)
    rep["word_swaps"] = {}
    for name, pr in WORD_SWAPS.items():
        for sd in range(swap_seeds):
            imgs, ths = TE.generate(model, pr, best, rows, dev, seed=500 + sd, shared_noise=True, thumb=thumb, return_thumbs=True)
            _save(out, f"swap-{name}-s{sd}", imgs, pr, ths, thumb)
            TE.save_grid(imgs, pr, out / f"swap-{name}-s{sd}.png", f"cfg {best:g}, same noise (seed {sd}), one word changed: {name}",
                         ncol=min(10, len(pr)) if name != "scenes" else 8)
            if name == "colour_bus":
                rep["word_swaps"].setdefault(name, []).append(colour_acc(clip, imgs, [(c, "bus") for c in COLOURS]))
    # FID at best cfg: reuse the sweep samples + generate the rest
    try:
        imgs_b, _ = gens[best]
        more = sel[n:n_fid]
        if len(more):
            extra = TE.generate(model, [d.val_caption(i) for i in more], best, rows, dev, seed=700, thumb=thumb)
            imgs_b = np.concatenate([imgs_b, extra])
        fg = inception_feats(imgs_b, dev); fr = inception_feats(d.val64(te), dev)
        rep["fid"] = {"fid_gen_vs_test": fid_from_feats(fg, fr), "n_gen": int(len(imgs_b)), "n_real": int(len(te)),
                      "real_floor_train2k_vs_test": rep["reference_real"].get("fid_real_train2k_vs_test")}
        log(f"final: FID {rep['fid']}")
    except Exception as exc:
        rep["fid"] = {"error": str(exc)[:300]}; log(f"final: FID failed {exc}")
    # memorisation: generated vs real test images, nearest training crop by CLIP
    try:
        gq = gens[best][0][:64]
        tri, tre = train_embeddings(clip, d, limit=nn_limit)
        sg, ig = nearest_train(clip, tri, tre, gq)
        sr, _ = nearest_train(clip, tri, tre, d.val64(sweep_idx[:64]))
        rep["memorisation"] = {"gen_nn_sim_mean": float(sg.mean()), "gen_nn_sim_max": float(sg.max()), "gen_frac_over_0.95": float((sg > 0.95).mean()),
                               "real_test_nn_sim_mean": float(sr.mean()), "real_test_nn_sim_max": float(sr.max()),
                               "real_frac_over_0.95": float((sr > 0.95).mean()), "n": int(len(gq))}
        save_nn_grid(gq[:32], d, ig[:32], sg[:32], caps[:32], out / "nearest-train.png",
                     "generated (left) vs nearest training image by CLIP (right)")
    except Exception as exc:
        rep["memorisation"] = {"error": str(exc)[:300]}
    rep["info_gain"] = info_gain(model, d, sel[:n_info], dev, thumb=thumb)
    rep["word_probe"] = word_probe(model, d, te, dev, thumb=thumb, n_max=256)
    rep["seconds"] = round(time.time() - t0, 1)
    (out / "final-eval.json").write_text(json.dumps(rep, indent=1) + "\n")
    log(f"final: done in {rep['seconds']:.0f}s best cfg {best:g}")
    return rep


def warm(dev):
    c = Clip(dev)
    e = c.texts(["a photo of a red bus"])
    m = inception(dev)
    print("WARM_OK clip", tuple(e.shape), "inception", type(m).__name__)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("ckpt", nargs="?"); ap.add_argument("--data"); ap.add_argument("--out")
    ap.add_argument("--n", type=int, default=200); ap.add_argument("--cfgs", type=float, nargs="*", default=[1.0, 2.0, 3.0, 4.0])
    ap.add_argument("--rows", type=int, default=256); ap.add_argument("--n-fid", type=int, default=1000)
    ap.add_argument("--n-info", type=int, default=256); ap.add_argument("--nn-limit", type=int, default=0)
    ap.add_argument("--warm", action="store_true"); ap.add_argument("--reference", action="store_true")
    ap.add_argument("--ref-n", type=int, default=1000); ap.add_argument("--no-fid", action="store_true")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    a = ap.parse_args()
    dev = torch.device(a.device)
    if a.warm:
        warm(dev); return 0
    d = CocoData(a.data); clip = Clip(dev)
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    if a.reference:
        r = reference(d, clip, dev, n=a.ref_n, fid=not a.no_fid)
        (out / "reference-real.json").write_text(json.dumps(r, indent=1) + "\n"); print(json.dumps(r, indent=1)); return 0
    from t2i_core import layout_of, make_model_l
    ck = torch.load(a.ckpt, map_location="cpu", weights_only=False)
    s = ck["settings_t2i"]; lay = layout_of(s)
    m = make_model_l(s["d_model"], s["n_layers"], s["n_heads"], s.get("pos", "learned"), lay)
    m.load_state_dict({k: v.float() if v.is_floating_point() else v for k, v in ck["model"].items()}); m.to(dev).eval()
    final_eval(m, d, out, dev, clip, n=a.n, cfgs=tuple(a.cfgs), rows=a.rows, n_info=a.n_info, n_fid=a.n_fid, nn_limit=a.nn_limit,
               thumb=int(s.get("thumb", 0) or 0))
    return 0


if __name__ == "__main__":
    sys.exit(main())
