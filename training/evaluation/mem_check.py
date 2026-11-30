#!/usr/bin/env python3
"""Memorisation check for the byte-model 1B (Nov 30 2026).
Queries: 1024 generated images at cfg3 + 1024 at cfg6 (the locked eval captions) + CONTROL = the 1024 real COCO test photos for the
same captions (never trained on). For each query, nearest neighbours over EVERY training row (splits['train'], ~22.96M) by
(1) CLIP ViT-B-32-quickgelu cosine (same CLIP as the eval) and (2) pixel distance on 32x32 RGB (center 64 crop, 2x2 avg).
Then a second model (DINOv2 ViT-S/14) re-scores the union of the top-K CLIP and top-K pixel candidates.
If generated images were copies, their best match would be much closer than the control's best match (a real unseen photo)."""
import argparse, json, os, sys, time, threading, queue
import numpy as np, torch, torch.nn.functional as F
ap = argparse.ArgumentParser()
ap.add_argument("--mix", required=True); ap.add_argument("--coco", required=True); ap.add_argument("--samples", required=True)
ap.add_argument("--out", required=True); ap.add_argument("--chunk", type=int, default=32768); ap.add_argument("--k", type=int, default=20)
ap.add_argument("--limit", type=int, default=0); ap.add_argument("--stub", action="store_true"); ap.add_argument("--readers", type=int, default=6)
a = ap.parse_args(); os.makedirs(a.out, exist_ok=True)
dev = "cuda" if torch.cuda.is_available() else "cpu"; half = torch.float16 if dev == "cuda" else torch.float32
def log(m):
    s = time.strftime("%H:%M:%S ") + m; print(s, flush=True); open(f"{a.out}/progress.log", "a").write(s + "\n")
X = np.load(f"{a.mix}/train72.npy", mmap_mode="r"); sp = np.load(f"{a.mix}/splits.npz")
tr = np.sort(sp["train"]).astype(np.int64)
if a.limit: tr = tr[: a.limit]
N = X.shape[0]; mask = np.zeros(N, bool); mask[tr] = True; last = int(tr[-1]) + 1
spc = np.load(f"{a.coco}/splits.npz"); V = np.load(f"{a.coco}/val72.npy", mmap_mode="r")
te = np.sort(spc["test"])[:1024]; real = np.ascontiguousarray(V[te][:, 4:68, 4:68])
g3 = np.load(f"{a.samples}/samples-final-cfg3-s1234.npz")["images"]; g6 = np.load(f"{a.samples}/samples-final-cfg6-s1234.npz")["images"]
Q = np.concatenate([g3, g6, real]); names = ["cfg3"] * 1024 + ["cfg6"] * 1024 + ["real"] * 1024
log(f"store rows {N}, train rows {len(tr)} (last {last}), queries {len(Q)}, dev {dev}")
# ---- models
if a.stub:
    def clip_emb(x): return F.normalize(F.adaptive_avg_pool2d(x.float(), 4).flatten(1), dim=-1)
    def dino_emb(x): return F.normalize(F.adaptive_avg_pool2d(x.float(), 2).flatten(1), dim=-1)
else:
    import open_clip, timm
    cm, _, _ = open_clip.create_model_and_transforms("ViT-B-32-quickgelu", pretrained="openai"); cm = cm.to(dev).eval().to(half)
    cmean = torch.tensor([0.48145466, 0.4578275, 0.40821073], device=dev).view(1, 3, 1, 1); cstd = torch.tensor([0.26862954, 0.26130258, 0.27577711], device=dev).view(1, 3, 1, 1)
    dm = timm.create_model("vit_small_patch14_dinov2.lvd142m", pretrained=True, img_size=224, num_classes=0).to(dev).eval().to(half)
    dmean = torch.tensor([0.485, 0.456, 0.406], device=dev).view(1, 3, 1, 1); dstd = torch.tensor([0.229, 0.224, 0.225], device=dev).view(1, 3, 1, 1)
    @torch.no_grad()
    def clip_emb(x):
        y = F.interpolate(x.float(), size=224, mode="bicubic", align_corners=False).clamp(0, 1)
        return F.normalize(cm.encode_image(((y - cmean) / cstd).to(half)).float(), dim=-1)
    @torch.no_grad()
    def dino_emb(x):
        y = F.interpolate(x.float(), size=224, mode="bicubic", align_corners=False).clamp(0, 1)
        return F.normalize(dm(((y - dmean) / dstd).to(half)).float(), dim=-1)
def to_t(u8):  # (B,64,64,3) uint8 numpy/torch -> (B,3,64,64) float 0..1 on dev
    t = torch.as_tensor(u8).to(dev, non_blocking=True)
    return t.permute(0, 3, 1, 2).float().div_(255)
def pix(x): return F.avg_pool2d(x, 2).flatten(1)  # 32x32x3 = 3072 dims, 0..1
@torch.no_grad()
def batched(fn, x, bs=1024): return torch.cat([fn(x[i:i + bs]) for i in range(0, len(x), bs)])
Qt = to_t(Q); qc = batched(clip_emb, Qt); qp = pix(Qt); qp2 = (qp * qp).sum(1, keepdim=True)
K = a.k; nq = len(Q)
bc = torch.full((nq, K), -9.0, device=dev); bci = torch.full((nq, K), -1, dtype=torch.long, device=dev)
bp = torch.full((nq, K), 1e9, device=dev); bpi = torch.full((nq, K), -1, dtype=torch.long, device=dev)
# ---- streaming pass over the store, several reader threads, in order
starts = list(range(0, last, a.chunk)); qq = queue.Queue(maxsize=a.readers * 2); res = {}
lock = threading.Lock(); nxt = iter(range(len(starts)))
def reader():
    while True:
        with lock:
            i = next(nxt, None)
        if i is None: return
        s = starts[i]; e = min(s + a.chunk, last); m = mask[s:e]
        if not m.any(): res[i] = (s, None, None)
        else:
            idx = np.nonzero(m)[0]; blk = np.ascontiguousarray(X[s:e])[idx][:, 4:68, 4:68]
            res[i] = (s, idx + s, torch.from_numpy(blk).pin_memory() if dev == "cuda" else torch.from_numpy(blk))
        while len(res) > a.readers * 3 and min(res) != i: time.sleep(0.05)
ths = [threading.Thread(target=reader, daemon=True) for _ in range(a.readers)]; [t.start() for t in ths]
t0 = time.time(); seen = 0
for i in range(len(starts)):
    while i not in res: time.sleep(0.01)
    s, gi, blk = res.pop(i)
    if blk is None: continue
    with torch.no_grad():
        x = to_t(blk); gi_t = torch.as_tensor(gi, device=dev)
        c = batched(clip_emb, x, 4096); sc = qc @ c.T
        v, j = torch.cat([bc, sc], 1).topk(K, dim=1); bci = torch.cat([bci, gi_t.expand(nq, -1)], 1).gather(1, j); bc = v
        p = pix(x); d = ((qp2 + (p * p).sum(1)[None] - 2 * qp @ p.T) / p.shape[1]).clamp_min_(0)
        v, j = torch.cat([bp, d], 1).topk(K, dim=1, largest=False); bpi = torch.cat([bpi, gi_t.expand(nq, -1)], 1).gather(1, j); bp = v
    seen += len(gi)
    if i % 50 == 0:
        el = time.time() - t0; log(f"chunk {i}/{len(starts)} rows {seen}/{len(tr)} {seen / max(el, 1e-6):.0f} img/s ETA {(len(tr) - seen) / max(seen / max(el, 1e-6), 1e-6) / 60:.1f} min")
        np.savez(f"{a.out}/partial.npz", bc=bc.cpu().numpy(), bci=bci.cpu().numpy(), bp=bp.cpu().numpy(), bpi=bpi.cpu().numpy(), seen=seen)
log(f"pass done rows {seen} in {(time.time() - t0) / 60:.1f} min")
# ---- second model re-check on the union of candidates
cand = torch.cat([bci, bpi], 1).cpu().numpy(); qd = batched(dino_emb, Qt)
dbest = np.zeros(nq, np.float32); didx = np.zeros(nq, np.int64)
for q in range(nq):
    u = np.unique(cand[q][cand[q] >= 0]); imgs = torch.from_numpy(np.ascontiguousarray(X[u][:, 4:68, 4:68]))
    e = dino_emb(to_t(imgs)); s_ = (qd[q:q + 1] @ e.T)[0]; j = int(s_.argmax()); dbest[q] = float(s_[j]); didx[q] = u[j]
bc_, bci_, bp_, bpi_ = bc.cpu().numpy(), bci.cpu().numpy(), bp.cpu().numpy(), bpi.cpu().numpy()
np.savez(f"{a.out}/nn.npz", names=np.array(names), clip=bc_, clip_idx=bci_, pix_mse=bp_, pix_idx=bpi_, dino_best=dbest, dino_idx=didx, rows_seen=seen)
# ---- summary
pr = lambda v: {"min": float(np.min(v)), "p1": float(np.percentile(v, 1)), "p50": float(np.median(v)), "p99": float(np.percentile(v, 99)), "max": float(np.max(v))}
S = {"train_rows_searched": int(seen), "train_rows_expected": int(len(tr)), "queries": {}}
nm = np.array(names); real_d = dbest[nm == "real"]; real_c = bc_[nm == "real", 0]; real_p = bp_[nm == "real", 0]
for g in ("cfg3", "cfg6", "real"):
    m = nm == g; d = dbest[m]; c = bc_[m, 0]; p = np.sqrt(bp_[m, 0])
    S["queries"][g] = {"dino_best_cos": pr(d), "clip_best_cos": pr(c), "pix_best_rmse": pr(p),
        "n_dino_ge_0.95": int((d >= 0.95).sum()), "n_dino_ge_0.90": int((d >= 0.90).sum()), "n_pix_rmse_le_0.05": int((p <= 0.05).sum()),
        "n_pix_rmse_le_0.08": int((p <= 0.08).sum()), "n_above_real_max_dino": int((d > real_d.max()).sum()), "n_above_real_p99_dino": int((d > np.percentile(real_d, 99)).sum()),
        "n_closer_than_real_min_pix": int((p < np.sqrt(real_p).min()).sum())}
json.dump(S, open(f"{a.out}/summary.json", "w"), indent=1); log("SUMMARY " + json.dumps(S))
# ---- sheets: generated (both cfgs) sorted by DINO similarity, top 32 next to their nearest training image; plus the same for control
from PIL import Image
def sheet(sel, fn, title_n=32):
    tiles = []
    for q in sel:
        nn = np.ascontiguousarray(X[didx[q]][4:68, 4:68]); pn = np.ascontiguousarray(X[bpi_[q, 0]][4:68, 4:68])
        tiles.append(np.concatenate([Q[q], np.full((64, 4, 3), 255, np.uint8), nn, np.full((64, 4, 3), 255, np.uint8), pn], 1))
    rows = [np.concatenate(tiles[i:i + 4], 1) if len(tiles[i:i + 4]) == 4 else None for i in range(0, len(tiles), 4)]
    rows = [np.concatenate([r, np.full((r.shape[0], 0, 3), 0, np.uint8)], 1) for r in rows if r is not None]
    pad = lambda r: np.concatenate([r, np.full((8, r.shape[1], 3), 255, np.uint8)], 0)
    im = np.concatenate([pad(r) for r in rows], 0); Image.fromarray(im).resize((im.shape[1] * 2, im.shape[0] * 2), Image.NEAREST).save(fn)
gen = np.where(nm != "real")[0]; top = gen[np.argsort(-dbest[gen])][:32]; sheet(top, f"{a.out}/closest-generated-32.png")
rl = np.where(nm == "real")[0]; topr = rl[np.argsort(-dbest[rl])][:32]; sheet(topr, f"{a.out}/closest-real-control-32.png")
rnd = np.random.RandomState(0).choice(gen, 32, replace=False); sheet(rnd, f"{a.out}/random-generated-32.png")
json.dump({"closest_generated": [{"q": int(q), "set": names[q], "dino": float(dbest[q]), "train_row": int(didx[q]), "clip": float(bc_[q, 0]), "pix_rmse": float(np.sqrt(bp_[q, 0]))} for q in top]},
          open(f"{a.out}/closest.json", "w"), indent=1)
log("ALLDONE")
