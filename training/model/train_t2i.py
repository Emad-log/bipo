#!/usr/bin/env python3
"""train_t2i: from-scratch byte-level text-to-image (Option S: 3dshapes 64x64), AR only.

One GPTByte (vocab 256), one byte sequence per example:
    [NUL pad][caption UTF-8 bytes][\\n][12,288 raw RGB bytes]          (model/t2i_core.py)
Tokenizer-free in the sense of MegaByte and BLT: no learned tokenizer, VQ, VAE, codec or outside pretrained parts. The CNN judge is evaluation-only.
Loss: next-byte CE on caption bytes + SEP + image bytes (--caption-weight, default 1.0; --image-only-loss sets 0).
Classifier-free guidance: the caption is dropped (empty) with prob --cap-drop (default 0.12); evals sample with cfg.
Same speed settings as train_v2: bf16 autocast, torch.compile, chosen SDPA backend, fused AdamW, TF32, data on GPU,
EMA weights for every eval / sample / snapshot, warm-up + cosine, residual dropout.
Evals every 10% (+ --extra-eval-steps):
  * image bits/dim + caption bits/byte (seen val), caption information gain bits/image (null / shuffled vs true; paired CI)
  * guided samples for held-out combos (unseen pair + unseen triple) scored by the judge (+ caption-shuffle control)
  * word-swap row (object colour sweep; col 0 = never-seen red cube), PNG + npy
  * EMA snapshot (bf16) + resumable ckpt-latest.pt; status.json every ~30 s; evals.jsonl
STOP RULE: at the first eval with frac >= --stop-rule-frac (0.2): stop if the caption is not measurably helping, i.e.
  null-caption information gain lower 95% bound <= --stop-min-gain-bits AND held-out colour accuracy <= --stop-max-hue-acc.
  Writes stop_rule.json, phase "stopped_rule", exit 0 (the driver then backs up and tears down).
After training: full final eval (evaluation/t2i_eval.py: cfg sweep 1-4, controls, word-swap grids) unless --no-final-eval.
Bench mode (--bench N): compile + time N steps, one JSON line (BENCH_RESULT), no evals.
2026-10-09 thumbnail first (--thumb T, 0 = off): [cap block][TxT RGB thumbnail (area mean of the real image)][SEP][image]; thumbnail
bytes are loss targets (--thumb-weight), sampled before the image; word probe / info gain score thumbnail + image (+ image-only).
"""
from __future__ import annotations
import argparse, copy, json, math, os, sys, time, traceback
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
for p in ("model", "data", "evaluation"):
    sys.path.insert(0, str(ROOT / p))
from shapes3d import ShapesData, caption  # noqa: E402
from t2i_core import (PREFIX, SEQ, IMG_BYTES, encode_captions, target_weights, joint_loss, make_model,
                      parse_band, apply_band_weight, to_stream, ORDERS, Layout, make_model_l, joint_loss_l, thumbnail)  # noqa: E402
import t2i_eval as TE  # noqa: E402


def now_iso():
    return time.strftime("%Y-%m-%dT%H:%M:%S%z")


def atomic_json(path: Path, obj):
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(obj, indent=1) + "\n")
    os.replace(tmp, path)


def atomic_save(obj, path: Path):
    tmp = path.with_suffix(path.suffix + ".tmp")
    with tmp.open("wb") as fh:
        torch.save(obj, fh); fh.flush(); os.fsync(fh.fileno())
    os.replace(tmp, path)


def set_sdpa(name: str):
    if not torch.cuda.is_available():
        return
    b = torch.backends.cuda
    if os.environ.get("BYTE_NO_CUDNN_SDPA") == "1" and name == "cudnn":   # 2026-11-28 B300: cuDNN SDPA has no plan here -> auto without cuDNN
        name = "auto"
    nocud = os.environ.get("BYTE_NO_CUDNN_SDPA") == "1"
    b.enable_flash_sdp(name in ("flash", "auto")); b.enable_cudnn_sdp(name in ("cudnn", "auto") and not nocud)
    b.enable_mem_efficient_sdp(name in ("efficient", "auto")); b.enable_math_sdp(name == "auto")


def add_residual_dropout(model, p):
    if p <= 0:
        return
    for blk in model.blocks:
        for mod in (blk.attn.proj, blk.ffn.down):
            mod.register_forward_hook(lambda m, inp, out: F.dropout(out, p, m.training))


class Trainer:
    def __init__(self, a):
        self.a = a
        self.out = Path(a.out); self.out.mkdir(parents=True, exist_ok=True); (self.out / "grids").mkdir(exist_ok=True)
        self.dev = torch.device(a.device); self.cuda = self.dev.type == "cuda"
        torch.manual_seed(a.seed)
        if self.cuda:
            torch.backends.cuda.matmul.allow_tf32 = True; torch.backends.cudnn.allow_tf32 = True
            set_sdpa(a.sdpa)
        self.cw = 0.0 if a.image_only_loss else a.caption_weight
        self.total_steps = max(1, a.images // a.batch)
        self.band = parse_band(a.band_weight)     # 2026-10-08 floor fix (None = off)
        self.layout = Layout(a.caption_repeat, a.thumb)    # 2026-10-09 caption repeat / thumbnail first (0, 0 = original layout)
        if self.band is not None and not self.layout.plain:
            raise ValueError("--band-weight is not supported together with --caption-repeat / --thumb")
        if a.batch % max(1, a.grad_accum):
            raise ValueError(f"--batch {a.batch} not divisible by --grad-accum {a.grad_accum}")
        self.model = make_model_l(a.d_model, a.n_layers, a.n_heads, a.pos, self.layout).to(self.dev)
        add_residual_dropout(self.model, a.dropout)
        self.ema = copy.deepcopy(self.model).eval()
        for p in self.ema.parameters():
            p.requires_grad_(False)
        self.n_params = sum(p.numel() for p in self.model.parameters())
        decay, no_decay = [], []
        for n, p in self.model.named_parameters():
            (decay if p.ndim >= 2 and "emb" not in n else no_decay).append(p)
        kw = dict(lr=a.lr, betas=(0.9, 0.95))
        if self.cuda:
            kw["fused"] = True
        self.opt = torch.optim.AdamW([{"params": decay, "weight_decay": a.weight_decay},
                                      {"params": no_decay, "weight_decay": 0.0}], **kw)
        self.fwd = torch.compile(self.model) if (a.compile and self.cuda) else self.model
        # data: training images resident on the device; factors (for captions) on the host
        self.data = ShapesData(Path(a.data))
        tr = self.data.splits["train"]
        if a.train_limit:
            tr = tr[:a.train_limit]
        t0 = time.time()
        self.train_imgs = torch.from_numpy(np.asarray(self.data.images[tr])).to(self.dev)      # (N, 12288) uint8
        self.train_fac = self.data.factors[tr]
        self.N = len(tr)
        print(f"data: {self.N} training images on {self.dev} in {time.time() - t0:.0f}s; held-out pair "
              f"{len(self.data.splits['heldout_pair'])}, triple {len(self.data.splits['heldout_triple'])}, val {len(self.data.splits['val'])}", flush=True)
        self.np_rng = np.random.default_rng(a.seed + 1)        # batch order + caption templates + caption dropout
        self.perm, self.perm_pos = None, 0
        # fixed eval prompts: object-colour word swap row + held-out combos
        rs = np.random.RandomState(5)
        hp, ht = self.data.splits["heldout_pair"], self.data.splits["heldout_triple"]
        k = max(0, a.eval_prompts - len(TE.WORD_SWAPS["object_colour_cube"])) // 2
        self.eval_idx = np.concatenate([rs.choice(hp, min(k, len(hp)), replace=False) if len(hp) else hp,
                                        rs.choice(ht, min(k, len(ht)), replace=False) if len(ht) else ht]).astype(np.int64)
        self.step, self.images_seen, self.evals = 0, 0, []
        self.step_offset, self.images_offset, self.init_info = 0, 0, None     # continuation (--init-from)
        self.loss_ema = self.img_ema = self.cap_ema = None
        self.ips = None; self.t_start = time.time(); self.status_t = 0.0; self.phase = "init"; self.stop_reason = None
        fr = [k / a.evals for k in range(1, a.evals + 1)]
        self.eval_steps = sorted({max(1, round(self.total_steps * f)) for f in fr} | set(a.extra_eval_steps or []))
        if a.resume:
            self.load(Path(a.resume))
        elif a.init_from:
            self.init_from(Path(a.init_from))

    # ---------------- data ----------------
    def next_batch(self):
        B = self.a.batch
        if self.perm is None or self.perm_pos + B > self.N:
            self.perm = self.np_rng.permutation(self.N); self.perm_pos = 0
        idx = self.perm[self.perm_pos:self.perm_pos + B]; self.perm_pos += B
        drop = self.np_rng.random(B) < self.a.cap_drop
        caps = ["" if dr else caption(f, self.np_rng) for f, dr in zip(self.train_fac[idx], drop)]
        pre, cm = encode_captions(caps)
        pre, cm = pre.to(self.dev, non_blocking=True), cm.to(self.dev, non_blocking=True)
        nat = self.train_imgs[torch.from_numpy(idx).to(self.dev)]
        img = to_stream(nat, self.a.order).long()   # natural -> stream order
        if self.layout.thumb:                       # thumbnail of the NATURAL image (area mean), always raster
            th = thumbnail(nat, self.layout.thumb)
            return self.layout.build(pre, img, th), self.layout.target_weights(cm, self.cw, self.a.thumb_weight)
        if self.layout.k:
            return self.layout.build(pre, img), self.layout.target_weights(cm, self.cw)
        return torch.cat([pre, img], 1), apply_band_weight(target_weights(cm, self.cw), caps, self.band)

    def lr_at(self, s):
        a = self.a
        if s < a.warmup:
            w0 = a.warmup_start_lr if a.warmup_start_lr is not None else 0.0
            return w0 + (a.lr - w0) * (s + 1) / a.warmup
        prog = min(1.0, (s - a.warmup) / max(1, self.total_steps - a.warmup))
        return a.lr * (a.min_lr_frac + (1 - a.min_lr_frac) * 0.5 * (1 + math.cos(math.pi * prog)))

    def autocast(self):
        return torch.autocast("cuda", dtype=torch.bfloat16) if self.cuda else torch.autocast("cpu", enabled=False)

    def train_step(self):
        for g in self.opt.param_groups:
            g["lr"] = self.lr_at(self.step)
        x, w = self.next_batch()
        self.model.train()
        ga = max(1, self.a.grad_accum)                  # 2026-10-09: micro-batches (same effective batch; memory / ga)
        mb = x.shape[0] // ga
        tot = None
        for k in range(ga):
            xs, ws = x[k * mb:(k + 1) * mb], w[k * mb:(k + 1) * mb]
            with self.autocast():
                logits, _, _ = self.fwd(xs[:, :-1])
                loss, img_ce, cap_ce = joint_loss_l(logits, xs, ws, self.layout)
            (loss / ga).backward()
            part = torch.stack([loss.detach(), img_ce, cap_ce]) / ga
            tot = part if tot is None else tot + part
            del logits
        loss, img_ce, cap_ce = tot[0], tot[1], tot[2]
        torch.nn.utils.clip_grad_norm_(self.model.parameters(), 1.0)
        self.opt.step(); self.opt.zero_grad(set_to_none=True)
        gs = self.step + self.step_offset
        d = min(self.a.ema, (1 + gs) / (10 + gs))
        with torch.no_grad():
            torch._foreach_lerp_(list(self.ema.parameters()), list(self.model.parameters()), 1 - d)
        self.step += 1; self.images_seen += self.a.batch
        return torch.stack([loss.detach(), img_ce, cap_ce])

    # ---------------- eval ----------------
    def judge(self):
        if not hasattr(self, "_judge"):
            from shapes_judge import load_judge
            self._judge = load_judge(device=self.dev)
        return self._judge

    @torch.no_grad()
    def evaluate(self):
        a = self.a
        self.phase = "eval"; self.write_status(force=True)
        t0 = time.time()
        if self.cuda:
            set_sdpa("auto")
        m = self.ema
        res = {"step": self.step, "frac": round(self.step / self.total_steps, 4), "images_seen": self.images_seen, "time": now_iso()}
        if self.step_offset:
            res["global_step"] = self.step + self.step_offset; res["images_seen_total"] = self.images_seen + self.images_offset
        if a.probe_images:
            tp = time.time()
            res["word_probe"] = TE.word_probe(m, self.data, TE.pick(self.data, "val", a.probe_images, 21), self.dev, a.eval_bs,
                                              order=a.order, repeat=a.caption_repeat, thumb=a.thumb)
            res["word_probe"]["seconds"] = round(time.time() - tp, 1)
        # teacher-forced: seen val + unseen pairs
        for t, split in (("seen", "val"), ("unseen", "heldout_pair")):
            sel = TE.pick(self.data, split, a.val_images, 3)
            if len(sel):
                res[f"info_{t}"] = TE.info_gain(m, self.data, sel, self.dev, a.eval_bs, order=a.order, repeat=a.caption_repeat,
                                                thumb=a.thumb)
        sv = res.get("info_seen") or res.get("info_unseen")
        res["bits_per_dim"] = sv["image_bits_per_dim"]; res["caption_bits_per_byte"] = sv["caption_bits_per_byte"]
        # guided samples: word-swap row + held-out prompts
        swap_f = np.array(TE.WORD_SWAPS["object_colour_cube"])
        tgt = np.concatenate([swap_f, self.data.factors[self.eval_idx]]) if len(self.eval_idx) else swap_f
        caps = TE.canon(tgt)
        ts = time.time()
        imgs, ths = TE.generate(m, caps, a.cfg, a.sample_rows, self.dev, seed=1234, order=a.order, repeat=a.caption_repeat,
                                thumb=a.thumb, return_thumbs=True)   # natural
        pred = TE.predict(self.judge(), imgs)
        ns = len(swap_f)
        sc = TE.score(pred[ns:], tgt[ns:]) if len(tgt) > ns else TE.score(pred, tgt)
        sc["hue_acc"] = TE.hue_acc(sc)
        perm = np.random.RandomState(7).permutation(len(tgt) - ns) if len(tgt) > ns else np.arange(ns)
        ctrl = TE.score(pred[ns:], tgt[ns:][perm]) if len(tgt) > ns else TE.score(pred, tgt[perm])
        sc["shuffle_control"] = {"all4": ctrl["all4"], "hue_acc": TE.hue_acc(ctrl)}
        sc["swap_row_object_acc"] = float((pred[:ns, 2] == swap_f[:, 2]).mean())
        sc["seconds"] = round(time.time() - ts, 1); sc["cfg"] = a.cfg
        if a.thumb:
            sc["thumb_consistency"] = TE.thumb_consistency(imgs[ns:], ths[ns:]) if len(tgt) > ns else TE.thumb_consistency(imgs, ths)
        res["heldout_samples"] = sc
        res["floor_acc"] = sc["floor"]
        # floor stop rule (continuation): the floor word still ignored at >= --floor-stop-frac -> stop, final eval anyway
        if a.floor_stop_frac < 1 and self.step / self.total_steps >= a.floor_stop_frac - 1e-9 \
                and not any("floor_stop_rule" in e for e in self.evals) and "word_probe" in res:
            fd = res["word_probe"]["floor"]["dbits"]
            stop = fd <= a.floor_stop_max_dbits and sc["floor"] <= a.floor_stop_max_acc
            wd = res["word_probe"]["wall"]["dbits"]
            if a.wall_stop_max_dbits is not None:       # 2026-10-09 caption repeat: wall AND floor still ignored -> stop
                stop = stop and wd <= a.wall_stop_max_dbits
            res["floor_stop_rule"] = {"frac": res["frac"], "floor_dbits": fd, "floor_acc": sc["floor"], "wall_dbits": wd,
                                      "max_dbits": a.floor_stop_max_dbits, "max_acc": a.floor_stop_max_acc,
                                      "wall_max_dbits": a.wall_stop_max_dbits, "stop": bool(stop)}
            if stop:
                self.stop_reason = (f"floor stop rule at {res['frac']:.0%}: floor word still ignored "
                                    f"(swap costs {fd:.2f} bits <= {a.floor_stop_max_dbits}, floor acc {sc['floor']:.2f} <= {a.floor_stop_max_acc}"
                                    + (f", wall swap {wd:.2f} bits <= {a.wall_stop_max_dbits}" if a.wall_stop_max_dbits is not None else "") + ")")
                self.stop_final_eval = bool(a.stop_final_eval)
                atomic_json(self.out / "stop_rule.json", {**res["floor_stop_rule"], "reason": self.stop_reason, "time": now_iso()})
        name = f"{a.tag}-step{self.step:07d}-cfg{a.cfg:g}"
        np.savez_compressed(self.out / "grids" / f"{name}.npz", images=imgs, captions=np.array(caps), factors=tgt, order=np.array(a.order),
                            caption_repeat=np.array(a.caption_repeat), thumb=np.array(a.thumb), thumbs=ths)
        if a.thumb:
            tc = sc.get("thumb_consistency") or {}
            TE.save_thumb_grid(imgs[:24], ths[:24], caps[:24], self.out / "grids" / f"{name}-thumbs.png",
                               f"{a.tag} step {self.step} ({res['frac']:.0%}): {a.thumb}x{a.thumb} thumbnail first (left) -> image (right); "
                               f"image vs own thumb MAE {tc.get('mae_own', float('nan')):.1f} (other sample's {tc.get('mae_shuffled', float('nan')):.1f})")
        TE.save_grid(imgs, caps, self.out / "grids" / f"{name}.png",
                     f"{a.tag} step {self.step} ({res['frac']:.0%}) cfg {a.cfg:g}: row 1 = colour swap (red cube never seen); "
                     f"held-out all4={sc['all4']:.2f} hue={sc['hue_acc']:.2f} (shuffled {sc['shuffle_control']['all4']:.2f}) "
                     f"bpd={res['bits_per_dim']:.3f}")
        # stop rule
        if self.step / self.total_steps >= a.stop_rule_frac - 1e-9 and not any("stop_rule" in e for e in self.evals):
            lo = sv["gain_bits_null_lo95"]                      # seen val: "is the caption helping at all?"
            stop = lo <= a.stop_min_gain_bits and sc["hue_acc"] <= a.stop_max_hue_acc
            res["stop_rule"] = {"frac": res["frac"], "null_gain_lo95_bits": lo, "heldout_hue_acc": sc["hue_acc"],
                                "min_gain_bits": a.stop_min_gain_bits, "max_hue_acc": a.stop_max_hue_acc, "stop": bool(stop)}
            if stop and a.stop_rule_frac < 1:
                self.stop_reason = (f"stop rule at {res['frac']:.0%}: caption not measurably helping "
                                    f"(null-gain lo95 {lo:.2f} bits <= {a.stop_min_gain_bits}, held-out hue acc {sc['hue_acc']:.2f} <= {a.stop_max_hue_acc})")
                atomic_json(self.out / "stop_rule.json", {**res["stop_rule"], "reason": self.stop_reason, "time": now_iso()})
        if self.cuda:
            set_sdpa(a.sdpa)
        snap = {"schema_version": 3, "model": {k: v.to(torch.bfloat16) if v.is_floating_point() else v for k, v in m.state_dict().items()},
                "settings_t2i": vars(a), "step": self.step, "ema": True, "data_manifest": self.data.manifest.get("split_sha256")}
        atomic_save(snap, self.out / f"ema-step{self.step:07d}.pt")
        self.save()
        res["eval_seconds"] = round(time.time() - t0, 1)
        self.evals.append(res)
        with (self.out / "evals.jsonl").open("a") as fh:
            fh.write(json.dumps(res) + "\n")
        self.phase = "train"; self.write_status(force=True)
        if self.cuda:
            torch.cuda.empty_cache()   # 2026-10-08: free eval blocks; training peaks at 168.7 of 183 GB
        return res

    # ---------------- checkpoint / status ----------------
    def save(self):
        ck = {"schema_version": 3, "model": self.model.state_dict(), "ema": self.ema.state_dict(), "optimizer": self.opt.state_dict(),
              "step": self.step, "images_seen": self.images_seen, "settings_t2i": vars(self.a), "evals": self.evals,
              "np_rng": self.np_rng.bit_generator.state, "perm": self.perm, "perm_pos": self.perm_pos,
              "cpu_rng": torch.get_rng_state(), "cuda_rng": torch.cuda.get_rng_state_all() if self.cuda else [],
              "step_offset": self.step_offset, "images_offset": self.images_offset, "init_info": self.init_info,
              "global_step": self.step + self.step_offset}
        atomic_save(ck, self.out / "ckpt-latest.pt")

    def load(self, path: Path):
        ck = torch.load(path, map_location="cpu", weights_only=False)
        if ck.get("settings_t2i", {}).get("order", "raster") != self.a.order:
            raise ValueError(f"--resume order mismatch: ckpt {ck['settings_t2i'].get('order', 'raster')} vs {self.a.order}")
        if (ck.get("settings_t2i", {}).get("caption_repeat", 0) or 0) != self.a.caption_repeat:
            raise ValueError(f"--resume caption_repeat mismatch: ckpt {ck['settings_t2i'].get('caption_repeat', 0)} vs {self.a.caption_repeat}")
        if (ck.get("settings_t2i", {}).get("thumb", 0) or 0) != self.a.thumb:
            raise ValueError(f"--resume thumb mismatch: ckpt {ck['settings_t2i'].get('thumb', 0)} vs {self.a.thumb}")
        self.model.load_state_dict(ck["model"]); self.ema.load_state_dict(ck["ema"]); self.opt.load_state_dict(ck["optimizer"])
        self.step, self.images_seen, self.evals = ck["step"], ck["images_seen"], ck["evals"]
        self.np_rng.bit_generator.state = ck["np_rng"]; self.perm, self.perm_pos = ck["perm"], ck["perm_pos"]
        torch.set_rng_state(ck["cpu_rng"])
        if self.cuda and ck["cuda_rng"]:
            torch.cuda.set_rng_state_all(ck["cuda_rng"])
        self.step_offset, self.images_offset = ck.get("step_offset", 0), ck.get("images_offset", 0)
        self.init_info = ck.get("init_info")

    def init_from(self, path: Path):
        """Continuation: weights + EMA + AdamW moments + data order from a FINISHED run's ckpt-latest.pt; a fresh step counter
        (0..total_steps) and a fresh, explicitly set LR schedule (--lr peak, --warmup from --warmup-start-lr, cosine to
        --min-lr-frac). The old run's evals are kept in init_info only. Architecture must match."""
        ck = torch.load(path, map_location="cpu", weights_only=False)
        old = ck.get("settings_t2i", {})
        for k in ("d_model", "n_layers", "n_heads", "pos"):
            if old.get(k) is not None and old[k] != getattr(self.a, k):
                raise ValueError(f"--init-from architecture mismatch on {k}: ckpt {old[k]} vs {getattr(self.a, k)}")
        if old.get("order", "raster") != self.a.order:
            raise ValueError(f"--init-from order mismatch: ckpt {old.get('order', 'raster')} vs {self.a.order}")
        if (old.get("caption_repeat", 0) or 0) != self.a.caption_repeat:
            raise ValueError(f"--init-from caption_repeat mismatch: ckpt {old.get('caption_repeat', 0)} vs {self.a.caption_repeat}")
        if (old.get("thumb", 0) or 0) != self.a.thumb:
            raise ValueError(f"--init-from thumb mismatch: ckpt {old.get('thumb', 0)} vs {self.a.thumb}")
        self.model.load_state_dict(ck["model"]); self.ema.load_state_dict(ck["ema"]); self.opt.load_state_dict(ck["optimizer"])
        for g in self.opt.param_groups:
            g["lr"] = self.lr_at(0)
        self.step_offset = int(ck["step"]) + int(ck.get("step_offset", 0))
        self.images_offset = int(ck["images_seen"]) + int(ck.get("images_offset", 0))
        if ck.get("np_rng") is not None:
            self.np_rng.bit_generator.state = ck["np_rng"]; self.perm, self.perm_pos = ck["perm"], ck["perm_pos"]
        self.init_info = {"path": str(path), "step": int(ck["step"]), "images_seen": int(ck["images_seen"]),
                          "old_lr": old.get("lr"), "old_images": old.get("images"), "old_tag": old.get("tag"),
                          "old_last_eval": (ck.get("evals") or [None])[-1]}
        print(f"init-from {path}: global step {self.step_offset}, images {self.images_offset}; continuation {self.total_steps} steps, "
              f"lr {self.lr_at(0):.2e} -> peak {self.a.lr:.2e} over {self.a.warmup} -> {self.a.lr * self.a.min_lr_frac:.2e}", flush=True)

    def write_status(self, force=False, extra=None):
        if not force and time.time() - self.status_t < 30:
            return
        self.status_t = time.time()
        a = self.a; left = self.total_steps - self.step
        le = None if not self.evals else {k: v for k, v in self.evals[-1].items()}
        st = {"updated_at": now_iso(), "tag": a.tag, "arm": "ar-t2i", "phase": self.phase, "order": a.order,
              "caption_repeat": a.caption_repeat, "thumb": a.thumb, "seq": self.layout.seq, "grad_accum": a.grad_accum,
              "shape": {"d_model": a.d_model, "n_layers": a.n_layers, "n_heads": a.n_heads, "pos": a.pos}, "params": self.n_params,
              "step": self.step, "total_steps": self.total_steps, "frac": round(self.step / self.total_steps, 4),
              "images_seen": self.images_seen, "images_target": self.total_steps * a.batch, "batch": a.batch,
              "lr": self.lr_at(min(self.step, self.total_steps - 1)), "train_loss_nats_ema": self.loss_ema,
              "train_image_nats_ema": self.img_ema, "train_caption_nats_ema": self.cap_ema, "caption_weight": self.cw,
              "img_per_s": self.ips, "eta_hours_train_only": None if not self.ips else round(left * a.batch / self.ips / 3600, 3),
              "elapsed_hours": round((time.time() - self.t_start) / 3600, 3), "sdpa": a.sdpa,
              "gpu": torch.cuda.get_device_name() if self.cuda else "cpu", "last_eval": le,
              "best_bits_per_dim": None if not self.evals else min(e["bits_per_dim"] for e in self.evals),
              "eval_steps": self.eval_steps, "stop_reason": self.stop_reason,
              "global_step": self.step + self.step_offset, "images_seen_total": self.images_seen + self.images_offset,
              "init_from": None if not self.init_info else {k: v for k, v in self.init_info.items() if k != "old_last_eval"},
              "word_probe_start": getattr(self, "probe_start", None),
              "word_probe_last": None if not le else le.get("word_probe"), "floor_acc_last": None if not le else le.get("floor_acc"),
              "floor_trend": [{"frac": e["frac"], "floor_dbits": (e.get("word_probe") or {}).get("floor", {}).get("dbits"),
                               "floor_acc": e.get("floor_acc")} for e in self.evals]}
        if extra:
            st.update(extra)
        atomic_json(self.out / "status.json", st)

    def make_gifs(self, best):
        """CPU-only byte-by-byte demo GIFs from the final samples (non-fatal)."""
        import subprocess
        fin = self.out / "final"
        jobs = []
        sw = fin / "swap-object_colour_cube-s0.npz"
        if sw.exists():   # same noise, one word changed: red (never seen) / orange / yellow / blue cube
            jobs.append((sw, [0, 1, 2, 6], fin / "demo-colour-swap-cubes.gif"))
        up = fin / f"samples-cfg{best:g}-unseen_pair.npz"
        if up.exists():
            z = np.load(up, allow_pickle=False)
            caps = [str(c) for c in z["captions"]]
            idx = [i for i, c in enumerate(caps) if "red cube" in c][:4]
            if idx:
                jobs.append((up, idx, fin / "demo-red-cube.gif"))
        for src, idx, dst in jobs:
            try:
                r = subprocess.run([sys.executable, str(ROOT / "evaluation/make_gif.py"), str(src), "--out", str(dst), "--order",
                                    self.a.order, "--caption-repeat", str(self.a.caption_repeat), "--thumb", str(self.a.thumb),
                                    "--idx", *map(str, idx)],
                                   capture_output=True, text=True, timeout=900)
                print(f"GIF {dst.name}: rc={r.returncode} {r.stdout.strip()[-200:]} {r.stderr.strip()[-300:]}", flush=True)
            except Exception as exc:
                print(f"GIF {dst.name} failed: {exc}", flush=True)

    # ---------------- loops ----------------
    def bench(self, n):
        for _ in range(max(3, self.a.bench_warmup)):
            self.train_step()
        if self.cuda:
            torch.cuda.synchronize(); torch.cuda.reset_peak_memory_stats()
        t0 = time.time(); acc = 0.0
        for _ in range(n):
            acc = acc + self.train_step()[0]
        if self.cuda:
            torch.cuda.synchronize()
        dt = time.time() - t0
        r = {"bench": True, "tag": self.a.tag, "sdpa": self.a.sdpa, "params": self.n_params, "batch": self.a.batch, "seq": self.layout.seq,
             "caption_repeat": self.a.caption_repeat, "thumb": self.a.thumb, "grad_accum": self.a.grad_accum,
             "steps": n, "seconds": round(dt, 3), "img_per_s": round(n * self.a.batch / dt, 2), "loss": float(acc) / n,
             "peak_mem_gb": round(torch.cuda.max_memory_allocated() / 1e9, 2) if self.cuda else None,
             "gpu": torch.cuda.get_device_name() if self.cuda else "cpu"}
        print("BENCH_RESULT " + json.dumps(r), flush=True)
        atomic_json(self.out / "bench.json", r)
        return r

    def run(self):
        a = self.a
        if a.probe_images and a.probe_at_start and self.step == 0:
            self.phase = "probe_start"; self.write_status(force=True)
            tp = time.time()
            with torch.no_grad():
                self.probe_start = TE.word_probe(self.ema, self.data, TE.pick(self.data, "val", a.probe_images, 21), self.dev, a.eval_bs,
                                                 order=a.order, repeat=a.caption_repeat, thumb=a.thumb)
            self.probe_start["seconds"] = round(time.time() - tp, 1); self.probe_start["global_step"] = self.step_offset
            atomic_json(self.out / "word_probe_start.json", self.probe_start)
            print("PROBE_START " + json.dumps(self.probe_start), flush=True)
            if self.cuda:
                torch.cuda.empty_cache()
        self.phase = "train"; self.write_status(force=True)
        win_t, win_n, acc, acc_n = time.time(), 0, None, 0
        while self.step < self.total_steps and not self.stop_reason:
            l = self.train_step()
            acc = l if acc is None else acc + l; acc_n += 1; win_n += a.batch
            if self.step % a.log_every == 0 or self.step == self.total_steps:
                lv, iv, cv = (float(v) / acc_n for v in acc); acc, acc_n = None, 0
                if not math.isfinite(lv):
                    raise RuntimeError(f"non-finite loss at step {self.step}")
                e = lambda old, new: new if old is None else 0.9 * old + 0.1 * new  # noqa: E731
                self.loss_ema, self.img_ema, self.cap_ema = e(self.loss_ema, lv), e(self.img_ema, iv), e(self.cap_ema, cv)
                if self.cuda:
                    torch.cuda.synchronize()
                dt = time.time() - win_t
                self.ips = round(win_n / dt, 2) if self.step > a.log_every else None
                win_t, win_n = time.time(), 0
                print(f"STEP {self.step}/{self.total_steps} loss={lv:.4f} img_bpd={iv / math.log(2):.3f} cap_bpb={cv / math.log(2):.3f} "
                      f"lr={self.lr_at(self.step):.2e} img/s={self.ips}", flush=True)
                self.write_status()
            if self.step in self.eval_steps:
                r = self.evaluate()
                print("EVAL " + json.dumps({k: v for k, v in r.items()}), flush=True)
                win_t, win_n = time.time(), 0
        if self.stop_reason:
            print("STOPPED " + self.stop_reason, flush=True)
            if not getattr(self, "stop_final_eval", False):
                self.phase = "stopped_rule"; self.write_status(force=True)
                return
        if a.final_eval:
            self.phase = "final_eval"; self.write_status(force=True)
            if self.cuda:
                set_sdpa("auto"); torch.cuda.empty_cache()
            rep = TE.final_eval(self.ema, self.data, self.out / "final", self.dev, self.judge(), n=a.final_n,
                                cfgs=tuple(a.cfg_sweep), rows=a.sample_rows, n_info=a.final_info, log=lambda s: print(s, flush=True),
                                swaps=a.final_swaps, swap_seeds=a.final_swap_seeds, order=a.order, repeat=a.caption_repeat, thumb=a.thumb)
            self._final_extra = {"final_eval": {"best_cfg": rep["best_cfg"], "sweep": rep["sweep"], "info_gain": rep["info_gain"],
                                                "seconds": rep["seconds"], "word_probe": rep.get("word_probe")}}
            try:
                ps = getattr(self, "probe_start", None)
                if ps is None and (self.out / "word_probe_start.json").exists():     # resumed trainer: start probe from disk
                    ps = json.loads((self.out / "word_probe_start.json").read_text())
                if a.pass_ref_probe:          # fresh run: compare the other words with a reference run, not with step 0
                    ps = load_ref_probe(a.pass_ref_probe)
                pb = pass_bar(rep, ps, a)
                atomic_json(self.out / "final" / "pass_bar.json", pb)
                self._final_extra["pass_bar"] = pb
                print("PASS_BAR " + json.dumps(pb), flush=True)
            except Exception as exc:
                print(f"pass bar failed: {exc}", flush=True)
            self.write_status(force=True, extra=self._final_extra)
            if a.gif:
                self.make_gifs(rep["best_cfg"])
        self.phase = "stopped_rule" if self.stop_reason else "done"
        self.write_status(force=True, extra=getattr(self, "_final_extra", None))


def load_ref_probe(path):
    """Reference word-probe JSON: either a bare probe ({"floor": {"dbits": ..}, ...}) or {"word_probe": {...}, ...}."""
    p = Path(path)
    if not p.is_absolute():
        p = ROOT / p
    d = json.loads(p.read_text())
    return d.get("word_probe", d)


def pass_bar(rep, probe_start, a):
    """2026-10-08 floor-fix pass bar, from the final eval (EMA) vs this run's start probe:
    floor swap >= --pass-floor-bits; held-out floor acc >= --pass-floor-acc and held-out all4 >= --pass-all4 at cfg --pass-cfg
    (both held-out tiers, each must pass); wall/object/size/shape swap costs no more than --pass-max-drop below the start probe."""
    key = f"cfg{a.pass_cfg:g}"
    sw = rep["sweep"].get(key) or {}
    wp = rep.get("word_probe") or {}
    held = {t: sw[t] for t in ("unseen_pair", "unseen_triple") if t in sw}
    out = {"cfg": key, "criteria": {}, "values": {}}
    fd = (wp.get("floor") or {}).get("dbits")
    out["values"]["floor_swap_bits"] = fd
    out["criteria"]["floor_swap"] = {"need": f">= {a.pass_floor_bits}", "value": fd, "pass": fd is not None and fd >= a.pass_floor_bits}
    for t, sc in held.items():
        out["values"][f"floor_acc_{t}"] = sc["floor"]; out["values"][f"all4_{t}"] = sc["all4"]
    if "seen" in sw:
        out["values"]["floor_acc_seen"] = sw["seen"]["floor"]; out["values"]["all4_seen"] = sw["seen"]["all4"]
    fa = min((sc["floor"] for sc in held.values()), default=None)
    a4 = min((sc["all4"] for sc in held.values()), default=None)
    out["criteria"]["heldout_floor_acc"] = {"need": f">= {a.pass_floor_acc} (min of held-out tiers)", "value": fa,
                                            "pass": fa is not None and fa >= a.pass_floor_acc}
    out["criteria"]["heldout_all4"] = {"need": f">= {a.pass_all4} (min of held-out tiers)", "value": a4, "pass": a4 is not None and a4 >= a.pass_all4}
    drops = {}
    for w in ("wall", "object", "size", "shape"):
        s0 = ((probe_start or {}).get(w) or {}).get("dbits"); s1 = (wp.get(w) or {}).get("dbits")
        ok = s0 is not None and s1 is not None and s1 >= (1 - a.pass_max_drop) * s0
        drops[w] = {"start_bits": s0, "final_bits": s1, "change": None if not s0 or s1 is None else round(s1 / s0 - 1, 4), "pass": ok}
    out["criteria"]["other_words_kept"] = {"need": f"each final >= {1 - a.pass_max_drop:.2f} x " +
                                                   ("reference run (" + a.pass_ref_probe + ")" if a.pass_ref_probe else "start"),
                                           "words": drops, "pass": all(d["pass"] for d in drops.values())}
    if a.pass_max_shuffle_all4 < 1:   # caption-shuffle control must collapse (it is reading the words, not drawing one favourite)
        sh = max(((sc.get("shuffle_control") or {}).get("all4", 1.0) for sc in held.values()), default=None)
        out["values"]["shuffle_all4_max"] = sh
        out["criteria"]["shuffle_control"] = {"need": f"<= {a.pass_max_shuffle_all4} (max of held-out tiers)", "value": sh,
                                              "pass": sh is not None and sh <= a.pass_max_shuffle_all4}
    out["pass"] = all(c["pass"] for c in out["criteria"].values())
    # 2026-10-09: the "other words kept" rule compares swap bits with a differently-ordered reference run and proved unfair
    # (floor-first: wall/shape/size >= 96% correct yet "failed" it). Report per-word judge accuracy and the verdict without it.
    out["per_word_acc"] = {t: {k: sc.get(k) for k in ("floor", "wall", "object", "scale_word", "shape", "orientation", "all4") if k in sc}
                           for t, sc in held.items()}
    out["pass_without_other_words_rule"] = all(c["pass"] for k, c in out["criteria"].items() if k != "other_words_kept")
    tcs = {t: sc["thumb_consistency"] for t, sc in held.items() if sc.get("thumb_consistency")}
    if tcs:
        out["thumb_consistency"] = tcs
    if any("dbits_image_only" in (wp.get(w) or {}) for w in ("floor", "wall", "object", "size", "shape")):
        out["word_probe_split"] = {w: {"thumb+image": (wp.get(w) or {}).get("dbits"), "image_only": (wp.get(w) or {}).get("dbits_image_only"),
                                       "thumb_only": (wp.get(w) or {}).get("dbits_thumb_only")}
                                   for w in ("floor", "wall", "object", "size", "shape")}
    return out


def parse(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", required=True); ap.add_argument("--out", required=True); ap.add_argument("--data", required=True)
    ap.add_argument("--d-model", type=int, default=512); ap.add_argument("--n-layers", type=int, default=10)
    ap.add_argument("--n-heads", type=int, default=8); ap.add_argument("--pos", default="learned", choices=["learned", "rope"])
    ap.add_argument("--images", type=int, default=1_500_000); ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--lr", type=float, default=3e-4); ap.add_argument("--min-lr-frac", type=float, default=0.1)
    ap.add_argument("--warmup", type=int, default=1000); ap.add_argument("--weight-decay", type=float, default=0.05)
    ap.add_argument("--dropout", type=float, default=0.1)
    ap.add_argument("--cap-drop", type=float, default=0.12, help="prob. of an empty caption (classifier-free guidance)")
    ap.add_argument("--caption-weight", type=float, default=1.0, help="loss weight of caption bytes (+SEP) per byte")
    ap.add_argument("--image-only-loss", action="store_true", help="loss on image bytes only (caption weight 0)")
    ap.add_argument("--ema", type=float, default=0.9995)
    ap.add_argument("--sdpa", default="cudnn", choices=["flash", "cudnn", "efficient", "auto"])
    ap.add_argument("--compile", action=argparse.BooleanOptionalAction, default=True)
    ap.add_argument("--device", default="cuda"); ap.add_argument("--seed", type=int, default=17)
    ap.add_argument("--train-limit", type=int, default=0, help="use only the first N training images (smoke tests)")
    ap.add_argument("--val-images", type=int, default=128); ap.add_argument("--eval-bs", type=int, default=8)
    ap.add_argument("--eval-prompts", type=int, default=48); ap.add_argument("--cfg", type=float, default=3.0)
    ap.add_argument("--sample-rows", type=int, default=256, help="max sampler rows per call (guided images use 2 rows)")
    ap.add_argument("--stop-rule-frac", type=float, default=0.2)
    ap.add_argument("--stop-min-gain-bits", type=float, default=2.0)
    ap.add_argument("--stop-max-hue-acc", type=float, default=0.25)
    ap.add_argument("--final-eval", action=argparse.BooleanOptionalAction, default=True)
    ap.add_argument("--final-n", type=int, default=200); ap.add_argument("--final-info", type=int, default=256)
    ap.add_argument("--cfg-sweep", type=float, nargs="*", default=[1.0, 2.0, 3.0, 4.0])
    ap.add_argument("--evals", type=int, default=10, help="number of evenly spaced evals (default every 10%%)")
    ap.add_argument("--final-swaps", nargs="*", help="subset of word-swap grids for the final eval (default all)")
    ap.add_argument("--final-swap-seeds", type=int, default=2)
    ap.add_argument("--extra-eval-steps", type=int, nargs="*")
    ap.add_argument("--log-every", type=int, default=50)
    ap.add_argument("--bench", type=int, default=0); ap.add_argument("--bench-warmup", type=int, default=8)
    ap.add_argument("--resume")
    ap.add_argument("--init-from", help="continue a finished run: weights+EMA+optimizer from its ckpt, fresh step counter + LR schedule")
    ap.add_argument("--warmup-start-lr", type=float, help="LR at warm-up step 0 (default 0); continuation: the old run's final LR")
    ap.add_argument("--probe-images", type=int, default=0, help="per-eval teacher-forced word-swap probe on N real val images (0=off)")
    ap.add_argument("--probe-at-start", action=argparse.BooleanOptionalAction, default=True)
    ap.add_argument("--floor-stop-frac", type=float, default=2.0, help="floor stop rule at the first eval >= this frac (>=1: off)")
    ap.add_argument("--floor-stop-max-dbits", type=float, default=1.0)
    ap.add_argument("--floor-stop-max-acc", type=float, default=0.2)
    ap.add_argument("--gif", action=argparse.BooleanOptionalAction, default=True)
    ap.add_argument("--band-weight", default="", help="ROW0:ROW1:K - multiply the loss weight of image rows [ROW0,ROW1) by K, "
                    "only for samples whose caption mentions the floor (e.g. 36:40:10). Eval NLL stays unweighted.")
    ap.add_argument("--pass-floor-bits", type=float, default=3.0); ap.add_argument("--pass-floor-acc", type=float, default=0.9)
    ap.add_argument("--pass-all4", type=float, default=0.9); ap.add_argument("--pass-cfg", type=float, default=3.0)
    ap.add_argument("--pass-max-drop", type=float, default=0.2)
    ap.add_argument("--pass-ref-probe", default="", help="JSON word probe of a reference run; 'other words kept' is judged "
                    "against it instead of this run's start probe (fresh runs start at ~0 bits)")
    ap.add_argument("--pass-max-shuffle-all4", type=float, default=2.0, help="pass bar: caption-shuffle all4 must be <= this (>=1: off)")
    ap.add_argument("--order", default="raster", choices=ORDERS, help="image byte order in the stream: raster (top row first) or "
                    "bottom_up (bottom row first = floor first). Samples are always returned/saved/judged top-down.")
    ap.add_argument("--caption-repeat", type=int, default=0, help="re-insert the caption block before every K-th image row "
                    "(K divides 64; 0 = off = original layout). Repeats are force-fed copies, never loss targets.")
    ap.add_argument("--thumb", type=int, default=0, help="thumbnail-first layout: write a TxT RGB thumbnail (area mean) after the "
                    "caption and before the image (T in 1,2,4,8,16,32; 0 = off = original layout)")
    ap.add_argument("--thumb-weight", type=float, default=1.0, help="loss weight per thumbnail byte (thumbnail layout only)")
    ap.add_argument("--grad-accum", type=int, default=1, help="split each batch into this many micro-batches (same effective batch)")
    ap.add_argument("--wall-stop-max-dbits", type=float, default=None, help="floor stop rule also requires wall swap <= this "
                    "(default: no wall condition)")
    ap.add_argument("--stop-final-eval", action=argparse.BooleanOptionalAction, default=True,
                    help="run the final eval / grids / GIFs after the floor(+wall) stop rule fires")
    return ap.parse_args(argv)


def main():
    a = parse()
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    tr = None
    try:
        tr = Trainer(a)
        tr.bench(a.bench) if a.bench else tr.run()
        (out / "exit.txt").write_text("0\n")
        return 0
    except BaseException as exc:
        tb = traceback.format_exc(); print(tb, flush=True)
        try:
            atomic_json(out / "failure.json", {"error": str(exc), "traceback": tb[-6000:], "time": now_iso()})
            if tr is not None:
                tr.phase = "failed"; tr.write_status(force=True, extra={"error": str(exc)[-500:]})
        finally:
            (out / "exit.txt").write_text("1\n")
        return 1


if __name__ == "__main__":
    sys.exit(main())
