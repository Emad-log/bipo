#!/usr/bin/env python3
"""train_t2i_coco: byte-level text-to-image on MS-COCO 2017 at 64x64, THUMBNAIL-FIRST layout (2026-10-09).

Same model / layout / loss / sampler as the 3dshapes thumbnail run (model/t2i_core.py, train_t2i.py); only the data and the judge change:
    [NUL pad + caption (<=128 UTF-8 bytes) + SEP: 129][8x8 RGB thumbnail: 192][SEP][64x64 RGB raster: 12,288]  = 12,610 bytes
Data (data/coco64.py): 72x72 center-crop store resident on the GPU; every sample = random 64x64 crop + h-flip (never when a
caption says left/right), one of its ~5 captions at random, empty caption with prob --cap-drop (CFG). The thumbnail is the
area mean of the crop. Held-out: val2017 (never trained) + 4 colour+object combos removed from train (green bus, blue train,
white horse, red truck).
Evals (EMA): val bits/dim + info gain (null / shuffled caption) on val_monitor, colour/object word-swap probe (teacher-forced
bits), ~110 guided samples at --cfg -> CLIP 32-way R@1 + shuffle control, colour accuracy (colour row + held-out pairs),
thumbnail consistency; grids, EMA snapshot, ckpt, status.json, evals.jsonl.
STOP RULES:
  20% (--stop-rule-frac): R@1 <= --stop-max-r1 (1.5 x chance) AND colour and object probe lo95 both <= --stop-max-probe-bits
      (1 bit) -> stop, no final eval (caption ignored).
  35% (--thumb-stop-frac): thumbnail ignored (image vs own sketch MAE > --thumb-stop-mae, 20) -> stop, no final eval.
  >= 35%: val image bits/dim rose at each of the last 2 evals (overfitting) -> stop WITH the final eval.
Final eval: evaluation/coco_eval.py final_eval (cfg sweep, colour / object accuracy, held-out pairs, null + shuffle controls,
FID-1k, memorisation, swap grids) + pass_bar.json + GIFs.
"""
from __future__ import annotations
import argparse, contextlib, copy, json, math, sys, time, traceback
from pathlib import Path
import numpy as np
import os as _os
RES = int(_os.environ.get("BYTE_RES", "64"))   # 2026-10-14 image side (see t2i_core.RES)
import torch

ROOT = Path(__file__).resolve().parents[1]
for p in ("model", "data", "evaluation"):
    sys.path.insert(0, str(ROOT / p))
from t2i_core import encode_captions, to_stream, Layout, make_model_l, joint_loss_l, thumbnail  # noqa: E402
from train_t2i import now_iso, atomic_json, atomic_save, set_sdpa, add_residual_dropout  # noqa: E402
from coco64 import CocoData, C0  # noqa: E402
import t2i_eval as TE  # noqa: E402
import coco_eval as CE  # noqa: E402
import ddp_util as DD  # noqa: E402  (2026-11-10 multi-GPU: no-op without torchrun)


_TRACE = _os.environ.get("BR_DDP_TRACE")   # test-only per-step trace dir (unset = off)


class Trainer:
    def __init__(self, a):
        self.a = a
        self.dist = DD.get()          # 2026-11-10: WORLD_SIZE > 1 (torchrun) -> DDP; otherwise off and nothing below changes
        dev = a.device                # (a.device itself is not changed: it is saved in settings_t2i)
        if self.dist.on:
            dev = self.dist.init(torch.device(a.device).type)
            if not self.dist.is_main:  # rank > 0 never writes into OUT: its files (status, stop jsons) go to a private scratch dir
                self.out_real = Path(a.out); self.out = self.out_real / f".rank{self.dist.rank}"
                self.out.mkdir(parents=True, exist_ok=True); (self.out / "grids").mkdir(exist_ok=True); self.dist.quiet_stdout(self.out)
        if not (self.dist.on and not self.dist.is_main):
            self.out = Path(a.out); self.out.mkdir(parents=True, exist_ok=True); (self.out / "grids").mkdir(exist_ok=True)
        self.dev = torch.device(dev); self.cuda = self.dev.type == "cuda"
        torch.manual_seed(a.seed)     # same on every rank: identical init (DDP also broadcasts rank 0's weights)
        if self.cuda:
            torch.backends.cuda.matmul.allow_tf32 = True; torch.backends.cudnn.allow_tf32 = True
            set_sdpa(a.sdpa)
        if not a.thumb:
            raise ValueError("train_t2i_coco is thumbnail-first only (--thumb T > 0)")
        self.cw = a.caption_weight
        self.total_steps = max(1, a.images // a.batch)
        self.layout = Layout(0, a.thumb)
        if a.batch % max(1, a.grad_accum):
            raise ValueError(f"--batch {a.batch} not divisible by --grad-accum {a.grad_accum}")
        # 2026-11-10 DDP: --batch stays the GLOBAL batch (LR / schedule / images_seen unchanged); each rank takes batch / world of it.
        # The single-GPU micro-batch (batch / grad_accum, the memory-tested size) is kept: per-rank grad-accum = rank_batch / micro.
        W = self.dist.world
        if a.batch % W:
            raise ValueError(f"--batch {a.batch} (global) not divisible by world size {W}")
        self.rank_batch = a.batch // W; micro = a.batch // max(1, a.grad_accum)
        if self.rank_batch <= micro:
            self.rank_ga = 1
        elif self.rank_batch % micro == 0:
            self.rank_ga = self.rank_batch // micro
        else:
            raise ValueError(f"per-GPU batch {self.rank_batch} not a multiple of the micro-batch {micro} (--batch {a.batch} / --grad-accum {a.grad_accum})")
        self.ddp = None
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
        self.fwd = torch.compile(self.model) if (a.compile and self.cuda and not self.dist.on) else self.model   # DDP: built at step 1
        # data: 72x72 training store on the device; captions + flip guard on the host
        self.data = CocoData(Path(a.data))
        tr = self.data.splits["train"]
        if a.train_limit:
            tr = tr[:a.train_limit]
        t0 = time.time()
        tr = np.asarray(tr); s72 = self.data.train72.shape[1:]
        self.s72 = int(s72[0]); self.tr_rows = tr
        if a.host_store:
            # 2026-11-24 (1B run): the store stays in HOST RAM. train72.npy is np.load(mmap_mode="r"): the OS page cache holds ONE copy
            # shared by all ranks of this VM (the 13-14M-row COCO+CC3M+CC12M store is ~200 GB, too big for a GPU). Each step this rank
            # gathers only its own rows (sorted, one memmap fancy-index) into a PINNED staging buffer and copies them to the GPU
            # non_blocking; the random crop / flip then run on the GPU exactly as before (same RNG draws, same crop math).
            self.train_imgs = None; self.host72 = self.data.train72
            self._pin = None
        else:
            # (N, 72, 72, 3) uint8 on the device, copied in ~1 GB chunks (2026-11-10: a full host copy per rank x 8 ranks = 8 x 33 GB RAM)
            self.train_imgs = torch.empty((len(tr),) + tuple(s72), dtype=torch.uint8, device=self.dev)
            ch = max(1, (1 << 30) // int(np.prod(s72)))
            for i in range(0, len(tr), ch):
                self.train_imgs[i:i + ch].copy_(torch.from_numpy(np.ascontiguousarray(self.data.train72[tr[i:i + ch]])))
        self.train_caps = [self.data.cap_train[int(i)] for i in tr]
        self.noflip = np.asarray(self.data.splits["noflip"])[tr]
        self.N = len(tr)
        self.ar64 = torch.arange(RES, device=self.dev)
        # 2026-11-24 COCO upweight (--coco-frac F > 0): the eval is COCO, but with CC12M COCO is ~0.9% of the rows. Each data epoch is
        # all N rows once PLUS extra COCO rows so that COCO is F of the epoch: floor(r) full extra copies of every COCO row + a random
        # subset for the fraction (r = F/(1-F) x N_other / N_coco - 1). COCO rows = train72 rows < manifest mix.coco_train_rows (the pack
        # puts COCO first). Drawn from np_rng like the plain permutation, so every DDP rank builds the SAME epoch and keeps its slice.
        self.coco_pos = None
        if a.coco_frac > 0:
            nc = int((self.data.manifest.get("mix") or {}).get("coco_train_rows", 0))
            if nc <= 0:
                raise ValueError("--coco-frac needs a mix store whose manifest has mix.coco_train_rows")
            self.coco_pos = np.flatnonzero(tr < nc).astype(np.int64)
            n_c, n_o = len(self.coco_pos), self.N - len(self.coco_pos)
            if n_c == 0 or n_o == 0 or not (0 < a.coco_frac < 1):
                raise ValueError(f"--coco-frac {a.coco_frac}: need 0<F<1 and both COCO ({n_c}) and other ({n_o}) rows")
            self.coco_extra = max(0.0, a.coco_frac / (1 - a.coco_frac) * n_o / n_c - 1.0)
        print(f"data: {self.N} training images {'in HOST RAM (page-cache memmap, pinned staging)' if a.host_store else f'on {self.dev}'} "
              f"in {time.time() - t0:.0f}s; hidden {len(self.data.splits['hidden'])}, "
              f"val_monitor {len(self.data.splits['val_monitor'])}, test {len(self.data.splits['test'])}"
              + ("" if self.coco_pos is None else f"; COCO upweight to {a.coco_frac:.3f}: {len(self.coco_pos)} COCO rows x (1 + {self.coco_extra:.3f}) "
                 f"per epoch of {self.epoch_len()} rows"), flush=True)
        self.np_rng = np.random.default_rng(a.seed + 1)        # batch order + crops + flips + caption choice + caption dropout
        self.perm, self.perm_pos = None, 0
        self.prompts = CE.eval_prompts(self.data, a.eval_val_prompts)
        self.step, self.images_seen, self.evals = 0, 0, []
        self.loss_ema = self.img_ema = self.cap_ema = None
        self.ips = None; self.t_start = time.time(); self.status_t = 0.0; self.phase = "init"; self.stop_reason = None
        self.stop_final_eval = False
        fr = [k / a.evals for k in range(1, a.evals + 1)]
        self.eval_steps = sorted({max(1, round(self.total_steps * f)) for f in fr} | set(a.extra_eval_steps or []))
        self._resync_at = set(self.eval_steps)
        if a.resume:
            self.load(Path(a.resume))
        if self.dist.on:
            if not self.dist.is_main:   # dropout RNG differs per rank (the data RNG np_rng stays shared: same global batch everywhere)
                torch.manual_seed(a.seed * 1000 + 7919 * self.dist.rank + self.step)
            print(f"DDP world {W} backend {self.dist.backend} device {self.dev} global_batch {a.batch} per_gpu_batch {self.rank_batch} "
                  f"per_gpu_grad_accum {self.rank_ga} micro_batch {self.rank_batch // self.rank_ga} lr {a.lr} (global batch fixed: LR and "
                  f"schedule as on 1 GPU; images_seen counts all GPUs)", flush=True)
        DD.TERM.install()

    def is_main(self):
        return not self.dist.on or self.dist.is_main

    def _cuda_rng(self):
        if not self.cuda:
            return []
        return [torch.cuda.get_rng_state()] if self.dist.on else torch.cuda.get_rng_state_all()   # DDP: never touch other ranks' GPUs

    # ---------------- DDP (2026-11-10) ----------------
    def _ddp_build(self, xs, ws):
        """Wrap the model in DDP at the first optimizer step. One probe forward/backward on this rank's first micro-batch (RNG state
        restored, grads dropped) finds parameters that get no gradient on any rank (hnet-fixed: the unused router q/k, hybrid: g_pad);
        those are frozen (AdamW skips grad-less params anyway, so training is unchanged) so DDP can run without find_unused_parameters.
        A parameter unused on SOME ranks only -> find_unused_parameters=True (logged)."""
        from torch.nn.parallel import DistributedDataParallel as DDP
        rng = torch.get_rng_state(); crng = torch.cuda.get_rng_state() if self.cuda else None
        ps = [p for p in self.model.parameters() if p.requires_grad]
        self.model.train()
        with self.autocast():
            logits, _, _ = self.model(xs[:, :-1])
            loss, _, _ = joint_loss_l(logits, xs, ws, self.layout)
        loss.backward(); del logits, loss
        used = self.dist.sum_ints([p.grad is not None for p in ps])
        self.opt.zero_grad(set_to_none=True)
        torch.set_rng_state(rng)
        if crng is not None:
            torch.cuda.set_rng_state(crng)
        names = {id(p): n for n, p in self.model.named_parameters()}
        frozen = [names[id(p)] for p, u in zip(ps, used) if u == 0]
        partial = [names[id(p)] for p, u in zip(ps, used) if 0 < u < self.dist.world]
        for p, u in zip(ps, used):
            if u == 0:
                p.requires_grad_(False)
        kw = dict(device_ids=[self.dev.index]) if self.cuda else {}
        import inspect
        sb = "forward_sync_buffers" if "forward_sync_buffers" in inspect.signature(DDP.__init__).parameters else "broadcast_buffers"
        kw[sb] = False                 # no BatchNorm-style buffers to sync (torch >= 2.14 renamed broadcast_buffers)
        self.ddp = DDP(self.model, find_unused_parameters=bool(partial), gradient_as_bucket_view=True, **kw)
        self.fwd = torch.compile(self.ddp) if (self.a.compile and self.cuda) else self.ddp
        print(f"DDP_READY world {self.dist.world} frozen_unused {frozen} partial_unused {partial} find_unused {bool(partial)} "
              f"compile {bool(self.a.compile and self.cuda)}", flush=True)

    def resync(self):
        """2026-11-24 review (T3): ranks can drift by float ulps (seen on CPU/gloo: after the 1st AdamW step one rank's g_pos differed by
        <= 7e-8 with bitwise-equal grads, params and optimizer state, and DDP never re-broadcasts parameters). After step 1 and at
        every eval step: compare a parameter checksum across ranks (logged as DDP_DRIFT when it differs) and broadcast rank 0's model +
        EMA parameters, so every rank trains, evaluates and checkpoints the same weights. Cost: one broadcast of the weights (~4 GB at
        1B, NVLink: well under a second) about ten times per run."""
        with torch.no_grad():
            ps = list(self.model.parameters()) + list(self.ema.parameters())
            ck = torch.tensor([float(sum(p.detach().double().sum() for p in self.model.parameters()))], dtype=torch.float64, device=self.dev)
            allck = [torch.zeros_like(ck) for _ in range(self.dist.world)]
            torch.distributed.all_gather(allck, ck)
            v = [float(x) for x in allck]
            if len(set(v)) > 1 and self.dist.is_main:
                print(f"DDP_DRIFT step {self.step} param checksum per rank {v} (max |d| {max(v) - min(v):.3e}): re-broadcast from rank 0", flush=True)
            for p in ps:
                torch.distributed.broadcast(p.data, 0)
            # review note: every rank must also draw the SAME global batches (data RNG + epoch position); a mismatch cannot be repaired
            import hashlib
            hs = hashlib.sha256(json.dumps([self.np_rng.bit_generator.state, int(self.perm_pos)], sort_keys=True, default=str).encode()).digest()[:7]
            dk = torch.tensor([int.from_bytes(hs, "big")], dtype=torch.int64, device=self.dev)
            alld = [torch.zeros_like(dk) for _ in range(self.dist.world)]
            torch.distributed.all_gather(alld, dk)
            if len({int(x) for x in alld}) > 1:
                raise RuntimeError(f"DDP_DATA_DESYNC step {self.step}: ranks hold different data RNG / epoch positions")

    def sync_stop(self):
        """Every step under DDP: all ranks agree on stop_reason (first rank that has one, rank order) and stop_final_eval."""
        if not self.dist.on:
            return
        f = self.dist.max_flags([(DD.TERM.signum or 1) if DD.TERM.flag else 0, bool(self.stop_reason), bool(self.stop_final_eval)])
        if f[0]:
            DD.TERM.flag = 1; DD.TERM.signum = DD.TERM.signum or f[0]
        if f[1]:
            rs = self.dist.gather(self.stop_reason)
            mine = self.stop_reason
            self.stop_reason = next(r for r in rs if r); self.stop_final_eval = bool(f[2])
            if self.is_main() and not mine and str(self.stop_reason).startswith("KC ") and not (self.out / "KC.json").exists():
                # hnet-learned chunk kill tripped on another rank (its KC.json went to its scratch dir): rank 0 records it
                atomic_json(self.out / "KC.json", {"reason": self.stop_reason[3:], "step": self.step, "time": now_iso(), "from_rank": rs.index(self.stop_reason)})

    def preempt_exit(self):
        """SIGTERM seen on any rank (agreed in sync_stop): rank 0 saves ckpt-latest (no stop_reason stored: a resume keeps
        training), all ranks exit PREEMPT_EXIT together."""
        t0 = time.time()
        if self.is_main():
            self.save()
            atomic_json(self.out / "PREEMPTED.json", {"step": self.step, "images_seen": self.images_seen, "signal": DD.TERM.signum,
                                                      "world": self.dist.world, "time": now_iso(), "save_seconds": round(time.time() - t0, 1)})
            (self.out / "exit.txt").write_text(f"{DD.PREEMPT_EXIT}\n")
            print(f"PREEMPT_SAVE step {self.step} images {self.images_seen}: ckpt-latest saved in {time.time() - t0:.1f}s, exit {DD.PREEMPT_EXIT}", flush=True)
        self.dist.finish()
        sys.stdout.flush()
        raise SystemExit(DD.PREEMPT_EXIT)

    # ---------------- data ----------------
    def host_rows(self, idx):
        """(B,) positions in the train split -> (B, S, S, 3) uint8 on the device, read from the host store (pinned staging buffer)."""
        rows = self.tr_rows[np.asarray(idx)]
        order = np.argsort(rows, kind="stable"); inv = np.empty_like(order); inv[order] = np.arange(len(order))
        x = np.asarray(self.host72[rows[order]])[inv]                                 # one sorted memmap read, back in batch order
        t = torch.from_numpy(np.ascontiguousarray(x))
        if self.cuda:
            if self._pin is None or self._pin.shape[0] < len(idx):
                self._pin = torch.empty((max(len(idx), 1),) + tuple(t.shape[1:]), dtype=torch.uint8).pin_memory()
            buf = self._pin[:len(idx)]; buf.copy_(t)
            return buf.to(self.dev, non_blocking=True)
        return t

    def crops(self, idx, oy, ox, flip):
        """(B,) train rows + crop offsets + flips -> natural (B, 12288) uint8 crops on the device."""
        oy = torch.as_tensor(oy, device=self.dev); ox = torch.as_tensor(ox, device=self.dev)
        r = oy[:, None] + self.ar64
        c = ox[:, None] + self.ar64
        c = torch.where(torch.as_tensor(flip, device=self.dev)[:, None], c.flip(1), c)
        if self.train_imgs is None:                                                    # host store: gather this rank's rows first
            src = self.host_rows(idx); b = torch.arange(len(idx), device=self.dev)
        else:
            src = self.train_imgs; b = torch.as_tensor(idx, device=self.dev)
        x = src[b[:, None, None], r[:, :, None], c[:, None, :]]                         # (B, 64, 64, 3)
        return x.reshape(len(idx), -1)

    def epoch_len(self):
        if self.coco_pos is None:
            return self.N
        k = int(self.coco_extra)
        return self.N + k * len(self.coco_pos) + int(round((self.coco_extra - k) * len(self.coco_pos)))

    def new_epoch(self):
        """One data epoch (positions into the train split). Plain: a permutation of N. Upweighted: N + extra COCO positions, shuffled.
        int32 when it fits (the permutation is saved in every checkpoint)."""
        if self.coco_pos is None:
            p = self.np_rng.permutation(self.N)
        else:
            k = int(self.coco_extra); frac = self.coco_extra - k
            extra = [np.tile(self.coco_pos, k)] if k else []
            nf = int(round(frac * len(self.coco_pos)))
            if nf:
                extra.append(self.np_rng.choice(self.coco_pos, nf, replace=False))
            p = np.concatenate([np.arange(self.N, dtype=np.int64)] + extra)
            p = p[self.np_rng.permutation(len(p))]
        return p.astype(np.int32) if self.N < 2 ** 31 - 1 else p

    def next_batch(self):
        a, B = self.a, self.a.batch
        if self.perm is None or self.perm_pos + B > len(self.perm):
            self.perm = self.new_epoch(); self.perm_pos = 0
        idx = self.perm[self.perm_pos:self.perm_pos + B].astype(np.int64); self.perm_pos += B
        span = self.s72 - RES + 1
        oy = self.np_rng.integers(0, span, B) if a.random_crop else np.full(B, C0)
        ox = self.np_rng.integers(0, span, B) if a.random_crop else np.full(B, C0)
        flip = (self.np_rng.random(B) < 0.5) & ~self.noflip[idx] if a.hflip else np.zeros(B, bool)
        drop = self.np_rng.random(B) < a.cap_drop
        pick = self.np_rng.random(B)
        if self.dist.on:   # same global draws on every rank (the data RNG / position stay global); keep this rank's slice
            sl = slice(self.dist.rank * self.rank_batch, (self.dist.rank + 1) * self.rank_batch)
            idx, oy, ox, flip, drop, pick = idx[sl], oy[sl], ox[sl], flip[sl], drop[sl], pick[sl]
        self._last_idx = idx
        caps = ["" if dr else self.train_caps[i][int(p * len(self.train_caps[i]))] for i, dr, p in zip(idx, drop, pick)]
        pre, cm = encode_captions(caps)
        pre, cm = pre.to(self.dev, non_blocking=True), cm.to(self.dev, non_blocking=True)
        nat = self.crops(idx, oy, ox, flip)
        img = to_stream(nat, "raster").long()
        th = thumbnail(nat, self.layout.thumb)
        return self.layout.build(pre, img, th), self.layout.target_weights(cm, self.cw, a.thumb_weight)

    def lr_at(self, s):
        a = self.a
        if s < a.warmup:
            return a.lr * (s + 1) / a.warmup
        prog = min(1.0, (s - a.warmup) / max(1, self.total_steps - a.warmup))
        return a.lr * (a.min_lr_frac + (1 - a.min_lr_frac) * 0.5 * (1 + math.cos(math.pi * prog)))

    def autocast(self):
        return torch.autocast("cuda", dtype=torch.bfloat16) if self.cuda else torch.autocast("cpu", enabled=False)

    def train_step(self):
        for g in self.opt.param_groups:
            g["lr"] = self.lr_at(self.step)
        x, w = self.next_batch()
        self.model.train()
        ga = self.rank_ga if self.dist.on else max(1, self.a.grad_accum)
        mb = x.shape[0] // ga
        if self.dist.on and self.ddp is None:
            self._ddp_build(x[:mb], w[:mb])
        tot = None
        for k in range(ga):
            xs, ws = x[k * mb:(k + 1) * mb], w[k * mb:(k + 1) * mb]
            sync = self.ddp.no_sync() if (self.ddp is not None and k < ga - 1) else contextlib.nullcontext()
            with sync:
                with self.autocast():
                    logits, _, _ = self.fwd(xs[:, :-1])
                    loss, img_ce, cap_ce = joint_loss_l(logits, xs, ws, self.layout)
                (loss / ga).backward()
            part = torch.stack([loss.detach(), img_ce, cap_ce]) / ga
            tot = part if tot is None else tot + part
            del logits
        if self.dist.on:   # global mean loss on every rank: logs, the non-finite check and K4 see the same number everywhere
            torch.distributed.all_reduce(tot); tot = tot / self.dist.world
        torch.nn.utils.clip_grad_norm_(self.model.parameters(), 1.0)
        self.opt.step()
        self.opt.zero_grad(set_to_none=True)
        d = min(self.a.ema, (1 + self.step) / (10 + self.step))
        with torch.no_grad():
            torch._foreach_lerp_(list(self.ema.parameters()), list(self.model.parameters()), 1 - d)
        self.step += 1; self.images_seen += self.a.batch
        if self.dist.on and (self.step == 1 or self.step in self._resync_at):
            self.resync()
        if _TRACE:   # test hook (smoke/test_ddp.py): this rank's batch rows, global loss, parameter checksum
            with torch.no_grad():
                ps = float(sum(p.detach().double().sum() for p in self.model.parameters()))
            with open(Path(_TRACE) / f"rank{self.dist.rank}.jsonl", "a") as fh:
                fh.write(json.dumps({"rank": self.dist.rank, "world": self.dist.world, "step": self.step, "idx": [int(i) for i in self._last_idx],
                                     "loss": float(tot[0]), "psum": ps}) + "\n")
        return tot

    # ---------------- eval ----------------
    def clip(self):
        if not hasattr(self, "_clip"):
            self._clip = CE.Clip(self.dev)
        return self._clip

    @torch.no_grad()
    def evaluate(self):
        a = self.a
        self.phase = "eval"; self.write_status(force=True)
        t0 = time.time()
        if self.cuda:
            set_sdpa("auto")
        m = self.ema
        frac = self.step / self.total_steps
        res = {"step": self.step, "frac": round(frac, 4), "images_seen": self.images_seen, "time": now_iso()}
        vm = self.data.splits["val_monitor"]
        sel = np.sort(np.random.RandomState(3).choice(vm, min(a.val_images, len(vm)), replace=False))
        res["info_val"] = CE.info_gain(m, self.data, sel, self.dev, a.eval_bs, thumb=a.thumb)
        res["bits_per_dim"] = res["info_val"]["image_bits_per_dim"]; res["caption_bits_per_byte"] = res["info_val"]["caption_bits_per_byte"]
        if a.probe_images:
            tp = time.time()
            res["word_probe"] = CE.word_probe(m, self.data, vm, self.dev, a.eval_bs, thumb=a.thumb, n_max=a.probe_images, seed=21)
            res["word_probe"]["seconds"] = round(time.time() - tp, 1)
        # guided samples: colour row (10) + held-out pairs (4) + val captions
        P = self.prompts; caps = P["caps"]; nr, nh = P["n_row"], P["n_hidden"]
        ts = time.time()
        imgs, ths = TE.generate(m, caps, a.cfg, a.sample_rows, self.dev, seed=1234, thumb=a.thumb, return_thumbs=True)
        cl = self.clip()
        vs = CE.caption_scores(cl, imgs[nr + nh:], caps[nr + nh:])
        row_pairs = [(c, "bus") for c in CE.COLOURS]
        rc = CE.colour_acc(cl, imgs[:nr], row_pairs)
        seen_idx = [k for k, (c, o) in enumerate(row_pairs) if (c, o) not in CE.HIDDEN_PAIRS]
        sc = {"val_captions": vs, "colour_row_acc": rc["acc"],
              "colour_row_seen_acc": CE.colour_acc(cl, imgs[:nr][seen_idx], [row_pairs[k] for k in seen_idx])["acc"],
              "heldout_pairs_colour_acc": CE.colour_acc(cl, imgs[nr:nr + nh], list(CE.HIDDEN_PAIRS))["acc"],
              "thumb_consistency": TE.thumb_consistency(imgs, ths), "cfg": a.cfg, "seconds": round(time.time() - ts, 1)}
        res["samples"] = sc
        res["r1"] = vs["r1"]; res["shuffle_r1"] = vs["shuffle_r1"]
        name = f"{a.tag}-step{self.step:07d}-cfg{a.cfg:g}"
        np.savez_compressed(self.out / "grids" / f"{name}.npz", images=imgs, captions=np.array(caps), order=np.array("raster"),
                            caption_repeat=np.array(0), thumb=np.array(a.thumb), thumbs=ths)
        tc = sc["thumb_consistency"] or {}
        TE.save_thumb_grid(imgs[:24], ths[:24], caps[:24], self.out / "grids" / f"{name}-thumbs.png",
                           f"{a.tag} step {self.step} ({frac:.0%}): 8x8 sketch (left) -> image (right); MAE own {tc.get('mae_own', float('nan')):.1f} "
                           f"(other {tc.get('mae_shuffled', float('nan')):.1f})")
        TE.save_grid(imgs, caps, self.out / "grids" / f"{name}.png",
                     f"{a.tag} step {self.step} ({frac:.0%}) cfg {a.cfg:g}: row 1 colour swap (green bus never seen), then 4 held-out pairs, "
                     f"then val captions. R@1 {vs['r1']:.3f} (chance {vs['chance_r1']:.3f}) shuffle {vs['shuffle_r1']:.3f} bpd {res['bits_per_dim']:.3f}", ncol=14)
        # stop rules
        wp = res.get("word_probe") or {}
        if frac >= a.stop_rule_frac - 1e-9 and not any("stop_rule" in e for e in self.evals):
            lo = [((wp.get(k) or {}).get("lo95")) for k in ("colour", "object")]
            lo_max = max([x for x in lo if x is not None], default=float("-inf"))
            stop = vs["r1"] <= a.stop_max_r1 and lo_max <= a.stop_max_probe_bits
            res["stop_rule"] = {"frac": res["frac"], "r1": vs["r1"], "max_r1": a.stop_max_r1, "probe_lo95": dict(zip(("colour", "object"), lo)),
                                "max_probe_bits": a.stop_max_probe_bits, "stop": bool(stop)}
            if stop and a.stop_rule_frac < 1:
                self.stop_reason = (f"stop rule at {frac:.0%}: caption ignored (R@1 {vs['r1']:.3f} <= {a.stop_max_r1}, colour/object swap "
                                    f"lo95 <= {a.stop_max_probe_bits} bits)")
                atomic_json(self.out / "stop_rule.json", {**res["stop_rule"], "reason": self.stop_reason, "time": now_iso()})
        if frac >= a.thumb_stop_frac - 1e-9 and not any("thumb_stop_rule" in e for e in self.evals):
            mae = tc.get("mae_own", float("inf"))
            stop = mae > a.thumb_stop_mae
            res["thumb_stop_rule"] = {"frac": res["frac"], "mae_own": mae, "max_mae": a.thumb_stop_mae, "stop": bool(stop)}
            if stop and not self.stop_reason:
                self.stop_reason = f"thumbnail stop at {frac:.0%}: image ignores its own sketch (MAE {mae:.1f} > {a.thumb_stop_mae})"
                atomic_json(self.out / "stop_rule.json", {**res["thumb_stop_rule"], "reason": self.stop_reason, "time": now_iso()})
        if frac >= a.thumb_stop_frac - 1e-9 and a.overfit_stop:
            b = [e["bits_per_dim"] for e in self.evals[-2:]] + [res["bits_per_dim"]]
            over = len(b) == 3 and b[2] > b[1] > b[0]
            res["overfit_check"] = {"bpd_last3": b, "stop": bool(over)}
            if over and not self.stop_reason:
                self.stop_reason = f"overfit stop at {frac:.0%}: val bits/dim rose 2 evals in a row {[round(x, 4) for x in b]}"
                self.stop_final_eval = True
                atomic_json(self.out / "stop_rule.json", {**res["overfit_check"], "reason": self.stop_reason, "time": now_iso()})
        if self.cuda:
            set_sdpa(a.sdpa)
        snap = {"schema_version": 3, "model": {k: v.to(torch.bfloat16) if v.is_floating_point() else v for k, v in m.state_dict().items()},
                "settings_t2i": vars(a), "step": self.step, "ema": True, "data_manifest": self.data.manifest.get("sha256")}
        atomic_save(snap, self.out / f"ema-step{self.step:07d}.pt")
        self.save()
        res["eval_seconds"] = round(time.time() - t0, 1)
        self.evals.append(res)
        with (self.out / "evals.jsonl").open("a") as fh:
            fh.write(json.dumps(res) + "\n")
        self.phase = "train"; self.write_status(force=True)
        if self.cuda:
            torch.cuda.empty_cache()
        return res

    # ---------------- checkpoint / status ----------------
    def save(self):
        ck = {"schema_version": 3, "model": self.model.state_dict(), "ema": self.ema.state_dict(), "optimizer": self.opt.state_dict(),
              "step": self.step, "images_seen": self.images_seen, "settings_t2i": vars(self.a), "evals": self.evals,
              "np_rng": self.np_rng.bit_generator.state, "perm": self.perm, "perm_pos": self.perm_pos, "data_n": self.N,
              "cpu_rng": torch.get_rng_state(), "cuda_rng": self._cuda_rng(), "world_size": self.dist.world}
        if not self.is_main():
            return
        atomic_save(ck, self.out / "ckpt-latest.pt")

    def load(self, path: Path):
        ck = torch.load(path, map_location="cpu", weights_only=False)
        s = ck.get("settings_t2i", {})
        for k in ("d_model", "n_layers", "n_heads", "pos", "thumb", "images", "batch"):
            if s.get(k) != getattr(self.a, k):
                raise ValueError(f"--resume mismatch on {k}: ckpt {s.get(k)} vs {getattr(self.a, k)}")
        self.model.load_state_dict(ck["model"]); self.ema.load_state_dict(ck["ema"]); self.opt.load_state_dict(ck["optimizer"])
        self.step, self.images_seen, self.evals = ck["step"], ck["images_seen"], ck["evals"]
        self.np_rng.bit_generator.state = ck["np_rng"]; self.perm, self.perm_pos = ck["perm"], ck["perm_pos"]
        if ck.get("data_n") is not None and ck["data_n"] != self.N:   # review note: a re-packed store (new VM) can have another N
            print(f"RESUME_DATA_CHANGED train rows {ck['data_n']} -> {self.N}: the saved permutation is dropped, a fresh epoch starts", flush=True)
            self.perm, self.perm_pos = None, 0
        torch.set_rng_state(ck["cpu_rng"])
        if self.cuda and ck["cuda_rng"]:
            if self.dist.on:
                torch.cuda.set_rng_state(ck["cuda_rng"][0])
            else:
                torch.cuda.set_rng_state_all(ck["cuda_rng"])

    def write_status(self, force=False, extra=None):
        if not force and time.time() - self.status_t < 30:
            return
        self.status_t = time.time()
        a = self.a; left = self.total_steps - self.step
        le = None if not self.evals else dict(self.evals[-1])
        st = {"updated_at": now_iso(), "tag": a.tag, "arm": "ar-t2i-coco", "phase": self.phase, "order": "raster", "thumb": a.thumb,
              "seq": self.layout.seq, "grad_accum": a.grad_accum,
              "shape": {"d_model": a.d_model, "n_layers": a.n_layers, "n_heads": a.n_heads, "pos": a.pos}, "params": self.n_params,
              "step": self.step, "total_steps": self.total_steps, "frac": round(self.step / self.total_steps, 4),
              "images_seen": self.images_seen, "images_target": self.total_steps * a.batch, "batch": a.batch,
              "lr": self.lr_at(min(self.step, self.total_steps - 1)), "train_loss_nats_ema": self.loss_ema,
              "train_image_nats_ema": self.img_ema, "train_caption_nats_ema": self.cap_ema,
              "img_per_s": self.ips, "eta_hours_train_only": None if not self.ips else round(left * a.batch / self.ips / 3600, 3),
              "elapsed_hours": round((time.time() - self.t_start) / 3600, 3), "sdpa": a.sdpa,
              "gpu": torch.cuda.get_device_name() if self.cuda else "cpu", "last_eval": le,
              "best_bits_per_dim": None if not self.evals else min(e["bits_per_dim"] for e in self.evals),
              "eval_steps": self.eval_steps, "stop_reason": self.stop_reason,
              "trend": [{"frac": e["frac"], "bpd": e["bits_per_dim"], "r1": e.get("r1"), "shuffle_r1": e.get("shuffle_r1"),
                         "colour_dbits": ((e.get("word_probe") or {}).get("colour") or {}).get("dbits"),
                         "object_dbits": ((e.get("word_probe") or {}).get("object") or {}).get("dbits")} for e in self.evals]}
        if extra:
            st.update(extra)
        atomic_json(self.out / "status.json", st)

    def make_gifs(self):
        import subprocess
        fin = self.out / "final"
        jobs = []
        for sd in ("s0",):
            p = fin / f"swap-colour_bus-{sd}.npz"
            if p.exists():
                jobs.append((p, [0, 2, 4, 9], fin / "demo-colour-swap-bus.gif"))
            p = fin / f"swap-object_field-{sd}.npz"
            if p.exists():
                jobs.append((p, [0, 1, 2, 3], fin / "demo-object-swap-field.gif"))
            p = fin / f"swap-scenes-{sd}.npz"
            if p.exists():
                jobs.append((p, [0, 1, 2, 3], fin / "demo-scenes.gif"))
        for src, idx, dst in jobs:
            try:
                r = subprocess.run([sys.executable, str(ROOT / "evaluation/make_gif.py"), str(src), "--out", str(dst), "--thumb", str(self.a.thumb),
                                    "--idx", *map(str, idx)], capture_output=True, text=True, timeout=900)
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
             "thumb": self.a.thumb, "grad_accum": self.a.grad_accum, "steps": n, "seconds": round(dt, 3),
             "img_per_s": round(n * self.a.batch / dt, 2), "loss": float(acc) / n,
             "peak_mem_gb": round(torch.cuda.max_memory_allocated() / 1e9, 2) if self.cuda else None,
             "gpu": torch.cuda.get_device_name() if self.cuda else "cpu"}
        if self.dist.on:   # img_per_s above is the WHOLE job (global batch / step time); cost per image = rate x world / img_per_s
            r.update(world_size=self.dist.world, per_gpu_batch=self.rank_batch, per_gpu_grad_accum=self.rank_ga)
        print("BENCH_RESULT " + json.dumps(r), flush=True)
        atomic_json(self.out / "bench.json", r)
        return r

    def _loop_eval(self):
        """2026-11-14 r2: the in-loop eval. Rank 0 evaluates (the others wait in sync_stop). A SIGTERM during it raises
        eval_guard.EvalAbort (CubTrainer evals): nothing is written for this eval, and the caller's TERM check exits 143."""
        if self.is_main():      # DDP: rank 0 evaluates; the others wait in sync_stop (gloo, long timeout)
            try:
                r = self.evaluate()
                print("EVAL " + json.dumps(r), flush=True)
            except Exception as e:   # noqa: BLE001
                if type(e).__name__ != "EvalAbort":
                    raise
                DD.TERM.flag = DD.TERM.flag or 1; self.phase = "train"
        self.sync_stop()

    def run(self):
        a = self.a
        self.phase = "train"; self.write_status(force=True)
        win_t, win_n, acc, acc_n = time.time(), 0, None, 0
        DD.TERM.armed = True
        if getattr(self, "need_step_eval", False) and not self.stop_reason:   # resumed AT an eval step whose eval never landed
            self.need_step_eval = False
            self._loop_eval()
            if DD.TERM.flag and not self.stop_reason:
                self.preempt_exit()
            win_t = time.time()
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
                self._loop_eval()
                win_t, win_n = time.time(), 0
            else:
                self.sync_stop()
            if DD.TERM.flag and not self.stop_reason:
                self.preempt_exit()
        DD.TERM.armed = False
        if not self.is_main():
            return
        if self.stop_reason:
            print("STOPPED " + self.stop_reason, flush=True)
            if not self.stop_final_eval:
                self.phase = "stopped_rule"; self.write_status(force=True)
                return
        if a.final_eval:
            self.phase = "final_eval"; self.write_status(force=True)
            if self.cuda:
                set_sdpa("auto"); torch.cuda.empty_cache()
            rep = CE.final_eval(self.ema, self.data, self.out / "final", self.dev, self.clip(), n=a.final_n, cfgs=tuple(a.cfg_sweep),
                                rows=a.sample_rows, n_info=a.final_info, n_fid=a.final_fid, n_null=a.final_null, nn_limit=a.final_nn_limit,
                                swap_seeds=a.final_swap_seeds, thumb=a.thumb, log=lambda s: print(s, flush=True),
                                object_per=a.final_object_per, colour_per=(a.final_colour_seen_per, a.final_colour_heldout_per), ref_n=a.final_ref_n)
            self._final_extra = {"final_eval": {k: rep.get(k) for k in ("best_cfg", "sweep", "colour_seen", "colour_heldout", "object",
                                                                        "fid", "null_caption_control", "memorisation", "seconds")}}
            try:
                pb = pass_bar(rep, self.evals, a)
                atomic_json(self.out / "final" / "pass_bar.json", pb)
                self._final_extra["pass_bar"] = pb
                print("PASS_BAR " + json.dumps(pb), flush=True)
            except Exception as exc:
                print(f"pass bar failed: {exc}", flush=True)
            self.write_status(force=True, extra=self._final_extra)
            if a.gif:
                self.make_gifs()
        self.phase = "stopped_rule" if self.stop_reason else "done"
        self.write_status(force=True, extra=getattr(self, "_final_extra", None))


def pass_bar(rep, evals, a):
    """Pilot pass bar (plan 2026-10-09). Numbers at cfg --pass-cfg on COCO test captions (unseen images)."""
    key = f"cfg{a.pass_cfg:g}"
    sw = rep["sweep"].get(key) or rep["sweep"].get(f"cfg{rep['best_cfg']:g}")
    ref = rep.get("reference_real") or {}
    c = {}
    c["r1"] = {"need": f">= {a.pass_r1}", "value": sw["r1"], "pass": sw["r1"] is not None and sw["r1"] >= a.pass_r1}
    c["shuffle_r1"] = {"need": f"<= {a.pass_max_shuffle_r1}", "value": sw["shuffle_r1"], "pass": sw["shuffle_r1"] <= a.pass_max_shuffle_r1}
    cs, ch = (rep.get("colour_seen") or {}).get("acc"), (rep.get("colour_heldout") or {}).get("acc")
    c["colour_seen"] = {"need": f">= {a.pass_colour_seen}", "value": cs, "pass": cs is not None and cs >= a.pass_colour_seen}
    c["colour_heldout"] = {"need": f">= {a.pass_colour_heldout}", "value": ch, "pass": ch is not None and ch >= a.pass_colour_heldout}
    o5, r5 = (rep.get("object") or {}).get("top5"), (ref.get("object") or {}).get("top5")
    c["object_top5_vs_real"] = {"need": f">= {a.pass_object_frac} x real ({r5})", "value": o5,
                                "pass": o5 is not None and r5 is not None and o5 >= a.pass_object_frac * r5}
    mae = (sw.get("thumb_consistency") or {}).get("mae_own")
    c["thumb_mae"] = {"need": f"<= {a.pass_thumb_mae}", "value": mae, "pass": mae is not None and mae <= a.pass_thumb_mae}
    b = [e["bits_per_dim"] for e in evals[-3:]]
    rising = len(b) == 3 and b[2] > b[1] > b[0]
    c["not_overfitting"] = {"need": "val bits/dim not rising over the last 2 evals", "value": b, "pass": not rising}
    return {"cfg": key, "criteria": c, "pass": all(v["pass"] for v in c.values()), "best_cfg": rep.get("best_cfg"),
            "reference_real": {"r1": (ref.get("caption") or {}).get("r1"), "object_top5": r5, "colour": (ref.get("colour") or {}).get("acc")},
            "chance": {"r1": sw.get("chance_r1"), "colour": 0.1, "object_top5": 5 / len(CE.OBJECTS)},
            "fid": rep.get("fid"), "null_caption_control_r1": (rep.get("null_caption_control") or {}).get("r1"),
            "heldout_per_pair": rep.get("colour_heldout_per_pair")}


def parse(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", required=True); ap.add_argument("--out", required=True); ap.add_argument("--data", required=True)
    ap.add_argument("--d-model", type=int, default=512); ap.add_argument("--n-layers", type=int, default=10)
    ap.add_argument("--n-heads", type=int, default=8); ap.add_argument("--pos", default="learned", choices=["learned", "rope"])
    ap.add_argument("--images", type=int, default=750_000); ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--lr", type=float, default=3e-4); ap.add_argument("--min-lr-frac", type=float, default=0.1)
    ap.add_argument("--warmup", type=int, default=1000); ap.add_argument("--weight-decay", type=float, default=0.05)
    ap.add_argument("--dropout", type=float, default=0.1)
    ap.add_argument("--cap-drop", type=float, default=0.12); ap.add_argument("--caption-weight", type=float, default=1.0)
    ap.add_argument("--thumb", type=int, default=8); ap.add_argument("--thumb-weight", type=float, default=1.0)
    ap.add_argument("--random-crop", action=argparse.BooleanOptionalAction, default=True)
    ap.add_argument("--hflip", action=argparse.BooleanOptionalAction, default=True)
    ap.add_argument("--ema", type=float, default=0.9995)
    ap.add_argument("--sdpa", default="cudnn", choices=["flash", "cudnn", "efficient", "auto"])
    ap.add_argument("--compile", action=argparse.BooleanOptionalAction, default=True)
    ap.add_argument("--device", default="cuda"); ap.add_argument("--seed", type=int, default=17)
    ap.add_argument("--train-limit", type=int, default=0)
    ap.add_argument("--host-store", action=argparse.BooleanOptionalAction, default=False,
                    help="2026-11-24: keep the 72x72 train store in host RAM (memmap + pinned staging), not on the GPU")
    ap.add_argument("--coco-frac", type=float, default=0.0, help="2026-11-24: upweight COCO rows to this fraction of each epoch (0 = off)")
    ap.add_argument("--val-images", type=int, default=128); ap.add_argument("--eval-bs", type=int, default=8)
    ap.add_argument("--eval-val-prompts", type=int, default=96); ap.add_argument("--cfg", type=float, default=3.0)
    ap.add_argument("--sample-rows", type=int, default=256)
    ap.add_argument("--probe-images", type=int, default=128)
    ap.add_argument("--stop-rule-frac", type=float, default=0.2)
    ap.add_argument("--stop-max-r1", type=float, default=1.5 / 32)
    ap.add_argument("--stop-max-probe-bits", type=float, default=1.0)
    ap.add_argument("--thumb-stop-frac", type=float, default=0.35)
    ap.add_argument("--thumb-stop-mae", type=float, default=20.0)
    ap.add_argument("--overfit-stop", action=argparse.BooleanOptionalAction, default=True)
    ap.add_argument("--final-eval", action=argparse.BooleanOptionalAction, default=True)
    ap.add_argument("--final-n", type=int, default=200); ap.add_argument("--final-info", type=int, default=256)
    ap.add_argument("--final-fid", type=int, default=1000); ap.add_argument("--final-null", type=int, default=100)
    ap.add_argument("--final-nn-limit", type=int, default=0); ap.add_argument("--final-swap-seeds", type=int, default=2)
    ap.add_argument("--cfg-sweep", type=float, nargs="*", default=[1.0, 2.0, 3.0, 4.0])
    ap.add_argument("--final-object-per", type=int, default=4); ap.add_argument("--final-ref-n", type=int, default=1000)
    ap.add_argument("--final-colour-seen-per", type=int, default=4); ap.add_argument("--final-colour-heldout-per", type=int, default=12)
    ap.add_argument("--evals", type=int, default=10); ap.add_argument("--extra-eval-steps", type=int, nargs="*")
    ap.add_argument("--log-every", type=int, default=50)
    ap.add_argument("--bench", type=int, default=0); ap.add_argument("--bench-warmup", type=int, default=8)
    ap.add_argument("--resume")
    ap.add_argument("--gif", action=argparse.BooleanOptionalAction, default=True)
    ap.add_argument("--grad-accum", type=int, default=1)
    ap.add_argument("--pass-cfg", type=float, default=3.0); ap.add_argument("--pass-r1", type=float, default=0.10)
    ap.add_argument("--pass-max-shuffle-r1", type=float, default=0.05)
    ap.add_argument("--pass-colour-seen", type=float, default=0.6); ap.add_argument("--pass-colour-heldout", type=float, default=0.4)
    ap.add_argument("--pass-object-frac", type=float, default=0.5); ap.add_argument("--pass-thumb-mae", type=float, default=5.0)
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
