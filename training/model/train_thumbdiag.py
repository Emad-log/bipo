#!/usr/bin/env python3
"""Caption -> 8x8 thumbnail ONLY (learnability diagnostic for COCO captions).
Sequence: [NUL pad + caption <= 128 B][SEP][8x8 RGB thumbnail 192 B] = 321 bytes (model input 320). Same byte model (GPTByte,
learned positions), same caption encoding, cap-drop and loss weights (caption + SEP + thumbnail = 1) as the COCO pilots.
Train: 116,991 COCO train images (4 hidden colour+object pairs removed), 1 of ~5 captions at random, 1 of 9 crops, h-flip
unless a caption says left/right. Eval (EMA, every --eval-every): on 1,000 val_monitor thumbnails, bits per thumbnail with the
own caption vs a shuffled caption vs no caption (paired, lo95), colour/object one-word swap probes (bits per thumbnail).
Final: cfg 1 and 3 samples -> colour row (10 colours of "bus", green bus held out) + 4 held-out pairs (x8 seeds), CLIP colour
accuracy, CLIP 32-way R@1 of upsampled thumbnails for 256 test captions vs the same metric on the REAL thumbnails.
Usage: python model/train_thumbdiag.py --data DIR --out DIR --tag T [--d-model 512 --n-layers 10 --n-heads 8] [--steps 12000]"""
from __future__ import annotations
import argparse, copy, json, math, sys, time
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F
HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent / "evaluation"), str(HERE.parent / "data")]
from t2i_core import encode_captions, PREFIX, SEP  # noqa: E402
from gpt_byte import GPTByte, Config  # noqa: E402
LN2 = math.log(2)
TB = 192
SEQ = PREFIX + TB                       # 321


def flip_thumb(t):                      # (..., 192) -> horizontally flipped 8x8 grid
    s = t.shape
    return t.reshape(*s[:-1], 8, 8, 3)[..., ::-1, :].reshape(s) if isinstance(t, np.ndarray) else \
        t.reshape(*s[:-1], 8, 8, 3).flip(-2).reshape(s)


def build(caps, th, dev):
    pre, cm = encode_captions(caps)
    x = torch.cat([pre, torch.as_tensor(np.asarray(th), dtype=torch.long)], 1).to(dev)
    w = torch.zeros(len(caps), SEQ, device=dev)
    w[:, :PREFIX - 1] = cm[:, :PREFIX - 1].float().to(dev); w[:, PREFIX - 1] = 1.0; w[:, PREFIX:] = 1.0
    return x, w[:, 1:]


def ac(dev):
    return torch.autocast("cuda", dtype=torch.bfloat16) if dev.type == "cuda" else torch.autocast("cpu", enabled=False)


@torch.no_grad()
def thumb_bits(model, caps, th, dev, bs=500):
    """bits per thumbnail (192 bytes), (n,) float64 on CPU."""
    out = []
    for b in range(0, len(caps), bs):
        x, _ = build(caps[b:b + bs], th[b:b + bs], dev)
        with ac(dev):
            lg = model(x[:, :-1])[0]
        ce = F.cross_entropy(lg.float()[:, PREFIX - 1:].reshape(-1, 256), x[:, PREFIX:].reshape(-1), reduction="none")
        out.append(ce.view(len(x), TB).sum(1).double().cpu() / LN2)
    return torch.cat(out).numpy()


def paired(d):
    d = np.asarray(d, np.float64); se = d.std(ddof=1) / math.sqrt(len(d))
    return {"bits": float(d.mean()), "lo95": float(d.mean() - 1.96 * se), "median": float(np.median(d)), "n": int(len(d))}


@torch.no_grad()
def sample(model, caps, cfg, dev, seed=0, bs=256):
    g = torch.Generator(device=dev).manual_seed(seed); out = []
    for b in range(0, len(caps), bs):
        c = caps[b:b + bs]; n = len(c)
        pre, _ = encode_captions(c + ([""] * n if cfg != 1.0 else []))
        x = pre.to(dev)
        for _ in range(TB):
            with ac(dev):
                lg = model(x)[0][:, -1].float()
            if cfg != 1.0:
                lg = lg[n:] + cfg * (lg[:n] - lg[n:])
            nxt = torch.multinomial(F.softmax(lg, -1), 1, generator=g)
            x = torch.cat([x, nxt.repeat(2, 1) if cfg != 1.0 else nxt], 1)
        out.append(x[:n, PREFIX:].cpu().numpy().astype(np.uint8))
    return np.concatenate(out)


def up64(th):                           # (n,192) uint8 -> (n, 64*64*3) uint8, bilinear
    t = torch.as_tensor(th).float().view(-1, 8, 8, 3).permute(0, 3, 1, 2)
    u = F.interpolate(t, size=64, mode="bilinear", align_corners=False).clamp(0, 255).round().byte()
    return u.permute(0, 2, 3, 1).reshape(len(th), -1).numpy()


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True); ap.add_argument("--out", required=True); ap.add_argument("--tag", required=True)
    ap.add_argument("--d-model", type=int, default=512); ap.add_argument("--n-layers", type=int, default=10); ap.add_argument("--n-heads", type=int, default=8)
    ap.add_argument("--steps", type=int, default=12000); ap.add_argument("--budget-min", type=float, default=0, help="cap training minutes (steps re-set at step 200)"); ap.add_argument("--batch", type=int, default=256)
    ap.add_argument("--lr", type=float, default=5e-4); ap.add_argument("--warmup", type=int, default=500)
    ap.add_argument("--cap-drop", type=float, default=0.12); ap.add_argument("--ema", type=float, default=0.999)
    ap.add_argument("--eval-every", type=int, default=1000); ap.add_argument("--eval-n", type=int, default=1000)
    ap.add_argument("--final-n", type=int, default=256); ap.add_argument("--seeds", type=int, default=8)
    ap.add_argument("--clip", action=argparse.BooleanOptionalAction, default=True)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu"); ap.add_argument("--seed", type=int, default=17)
    # 2026-10-20 p4x: the 4x front OOM'd at batch 256 in one pass. --grad-accum K splits each --batch into K micro-batches; the loss is
    # normalised by the FULL batch's weight sum, so gradients (and LR / steps / data order) equal the one-pass batch exactly.
    ap.add_argument("--grad-accum", type=int, default=1)
    ap.add_argument("--oom-retries", type=int, default=2, help="CUDA OOM on step 1 only: halve micro, double accum, retry (max N)")
    a = ap.parse_args(argv)
    assert a.batch % a.grad_accum == 0, f"--batch {a.batch} not divisible by --grad-accum {a.grad_accum}"
    import coco_eval as CE
    # 2026-11-24 (1B run) multi-GPU S1 under torchrun (bigrun/trainpy.sh, BR_NGPU=N): every rank draws the SAME global batch (same rng)
    # and trains on its contiguous slice; the loss is normalised by the GLOBAL batch weight and x world (DDP averages gradients), so the
    # update equals the 1-GPU update (tested: smoke/test_s1_ddp.sh). Rank 0 alone evaluates, writes files and runs the final samples /
    # CLIP after the others leave. WORLD_SIZE unset -> exactly the old single-process path.
    import ddp_util as DD
    dist = DD.get()
    if dist.on:
        assert not a.budget_min, "--budget-min is not supported under DDP (ranks would pick different step counts)"
        a.device = dist.init("cuda" if str(a.device).startswith("cuda") else "cpu")
        dist.quiet_stdout(Path(a.out) / f".rank{dist.rank}")
        a.oom_retries = 0
    main_rank = not dist.on or dist.is_main
    dev = torch.device(a.device); torch.manual_seed(a.seed); rng = np.random.default_rng(a.seed + 1)
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    z = np.load(Path(a.data) / "thumbs.npz"); caps = json.loads((Path(a.data) / "caps.json").read_text())
    tr, va, noflip, nvm = z["train"], z["val"], z["noflip"], int(z["n_val_monitor"])
    ctr, cva = caps["train"], caps["val"]
    model = GPTByte(Config(d_model=a.d_model, n_layers=a.n_layers, n_heads=a.n_heads, max_seq_len=SEQ, pos_type="learned",
                           tie_embeddings=False)).to(dev)
    ema = copy.deepcopy(model).eval()
    for p in ema.parameters():
        p.requires_grad_(False)
    n_params = sum(p.numel() for p in model.parameters())
    dec = [p for n, p in model.named_parameters() if p.ndim >= 2 and "emb" not in n]
    nod = [p for n, p in model.named_parameters() if not (p.ndim >= 2 and "emb" not in n)]
    opt = torch.optim.AdamW([{"params": dec, "weight_decay": 0.1}, {"params": nod, "weight_decay": 0.0}], lr=a.lr, betas=(0.9, 0.95))
    # eval set: val_monitor thumbnails with their fixed caption
    ev = np.arange(min(a.eval_n, nvm))
    ev_caps = [cva[i][(i * 7) % len(cva[i])] for i in ev]; ev_th = va[ev]
    perm = CE.derange(len(ev), 10)
    probes = {}
    prng = np.random.RandomState(21)
    for kind in ("colour", "object"):
        rows = []
        for i in range(nvm):
            for c in cva[i]:
                s = CE._swap_word(c, kind, prng)
                if s is not None:
                    rows.append((i, c, s)); break
            if len(rows) >= 256:
                break
        probes[kind] = rows
    log = (out / "train.log").open("a") if main_rank else None; evf = (out / "evals.jsonl").open("a") if main_rank else None
    def P(*s):
        msg = " ".join(str(x) for x in s); print(msg, flush=True)
        if log:
            log.write(msg + "\n"); log.flush()
    W = dist.world if dist.on else 1; rk = dist.rank if dist.on else 0; fwd = model
    if dist.on:
        # parameters no S1 step ever touches (image patch embedding, local decoder, g2l, lm_head: the flat front path skips them) get
        # no gradient on any rank: freeze them (AdamW skips grad-less params anyway, so the update is unchanged) so DDP needs no
        # find_unused_parameters. Found with one probe forward/backward on a dummy batch; grads dropped.
        from torch.nn.parallel import DistributedDataParallel as DDP
        xp, wp = build(["probe"], np.zeros((1, TB), np.uint8), dev)
        with ac(dev):
            lp = model(xp[:, :-1])[0]
        (lp.float().sum() * 0).backward()
        frozen = [n for n, p in model.named_parameters() if p.requires_grad and p.grad is None]
        for n, p in model.named_parameters():
            if p.grad is None:
                p.requires_grad_(False)
        opt.zero_grad(set_to_none=True); del lp
        fwd = DDP(model, device_ids=[dev.index] if dev.type == "cuda" else None, broadcast_buffers=False)
        rb = a.batch // W; assert a.batch % W == 0, f"--batch {a.batch} not divisible by world {W}"
        micro0 = min(a.batch // a.grad_accum, rb); assert rb % micro0 == 0, f"per-rank batch {rb} not a multiple of micro {micro0}"
        P(f"S1_DDP world {W} backend {dist.backend} per_rank_batch {rb} micro {micro0} per_rank_accum {rb // micro0} frozen {len(frozen)} params "
          f"(global batch {a.batch}, same LR / steps / data order as 1 GPU)")
    P(f"params {n_params / 1e6:.2f}M train {len(tr)} val {len(va)} probes", {k: len(v) for k, v in probes.items()}, vars(a))

    def evaluate(step):
        m = ema; t0 = time.time()
        own = thumb_bits(m, ev_caps, ev_th, dev)
        shuf = thumb_bits(m, [ev_caps[k] for k in perm], ev_th, dev)
        null = thumb_bits(m, [""] * len(ev), ev_th, dev)
        r = {"step": step, "thumb_bits_per_byte_own": float(own.mean() / TB), "thumb_bits_per_byte_null": float(null.mean() / TB),
             "gain_vs_shuffled": paired(shuf - own), "gain_vs_null": paired(null - own)}
        for kind, rows in probes.items():
            ii = [q[0] for q in rows]
            b = thumb_bits(m, [q[1] for q in rows], va[ii], dev); o = thumb_bits(m, [q[2] for q in rows], va[ii], dev)
            r[f"swap_{kind}"] = paired(o - b)
        r["seconds"] = round(time.time() - t0, 1)
        evf.write(json.dumps(r) + "\n"); evf.flush()
        P(f"EVAL step {step}: bpb own {r['thumb_bits_per_byte_own']:.3f} null {r['thumb_bits_per_byte_null']:.3f} | gain vs shuffled "
          f"{r['gain_vs_shuffled']['bits']:.2f} (lo95 {r['gain_vs_shuffled']['lo95']:.2f}) vs null {r['gain_vs_null']['bits']:.2f} | "
          f"colour swap {r['swap_colour']['bits']:.2f} (lo95 {r['swap_colour']['lo95']:.2f}) object swap {r['swap_object']['bits']:.2f} "
          f"(lo95 {r['swap_object']['lo95']:.2f}) bits/thumbnail")
        return r

    t0 = time.time(); N = len(tr); order = rng.permutation(N); pos = 0; lema = None
    step = -1
    while step + 1 < a.steps:
        step += 1
        lr = a.lr * (step + 1) / a.warmup if step < a.warmup else \
            a.lr * (0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * (step - a.warmup) / max(1, a.steps - a.warmup))))
        for g in opt.param_groups:
            g["lr"] = lr
        if pos + a.batch > N:
            order = rng.permutation(N); pos = 0
        idx = order[pos:pos + a.batch]; pos += a.batch
        crop = rng.integers(0, 9, len(idx)); th = tr[idx, crop]
        fl = (rng.random(len(idx)) < 0.5) & ~noflip[idx]
        th = np.where(fl[:, None], flip_thumb(th), th)
        pick = rng.random(len(idx)); drop = rng.random(len(idx)) < a.cap_drop
        cs = ["" if d else ctr[i][int(p * len(ctr[i]))] for i, d, p in zip(idx, drop, pick)]
        x, w = build(cs, th, dev)
        model.train()
        wsum = w.sum()
        if dist.on:          # this rank's contiguous slice of the global batch; loss x W because DDP averages over ranks
            x, w = x[rk * rb:(rk + 1) * rb], w[rk * rb:(rk + 1) * rb]
        while True:
            micro = micro0 if dist.on else len(x) // a.grad_accum; nacc = len(x) // micro; oom = False
            try:
                opt.zero_grad(set_to_none=True); tl_sum = 0.0
                for k in range(nacc):
                    xs, ws = x[k * micro:(k + 1) * micro], w[k * micro:(k + 1) * micro]
                    sync = (not dist.on) or k == nacc - 1
                    import contextlib
                    with (contextlib.nullcontext() if sync else fwd.no_sync()):
                        with ac(dev):
                            lg = fwd(xs[:, :-1])[0]
                        ce = F.cross_entropy(lg.float().reshape(-1, 256), xs[:, 1:].reshape(-1), reduction="none").view(len(xs), -1)
                        loss = (ce * ws).sum() / wsum * W  # full-batch normalisation: sum over micro-batches (and ranks) == one-pass loss
                        loss.backward()
                    tl_sum += ce[:, PREFIX - 1:].detach().sum().item()
                    del lg, ce, loss
            except torch.OutOfMemoryError:
                if step != 0 or a.oom_retries <= 0 or micro < 2:
                    raise
                oom = True
            if not oom:
                break
            opt.zero_grad(set_to_none=True); lg = ce = loss = None; torch.cuda.empty_cache()
            a.oom_retries -= 1; a.grad_accum *= 2
            P(f"S1_OOM_FALLBACK step 1: CUDA OOM at micro {micro} -> micro {len(x) // a.grad_accum} x accum {a.grad_accum} "
              f"(effective batch {len(x)} unchanged; {a.oom_retries} retries left)")
            if dev.type == "cuda":
                torch.cuda.reset_peak_memory_stats()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0); opt.step()
        if dist.on:          # logging only: thumbnail loss summed over all ranks (control group, CPU)
            import torch.distributed as tdist
            tt = torch.tensor([tl_sum], dtype=torch.float64); tdist.all_reduce(tt, group=dist.ctl); tl_sum = float(tt[0])
        if step == 0:
            pk = round(torch.cuda.max_memory_allocated() / 1e9, 2) if dev.type == "cuda" else None
            P(f"S1_MEM step 1 peak_gb {pk} micro {len(x) // a.grad_accum} accum {a.grad_accum} batch {len(x)}")
            if main_rank:
                (out / "s1-mem.json").write_text(json.dumps({"peak_gb": pk, "micro": len(x) // a.grad_accum, "grad_accum": a.grad_accum,
                                                              "batch": len(x), "world": W}))
        d = min(a.ema, (1 + step) / (10 + step))
        with torch.no_grad():
            torch._foreach_lerp_(list(ema.parameters()), list(model.parameters()), 1 - d)
        tl = tl_sum / (len(x) * W * (SEQ - PREFIX)) / LN2
        lema = tl if lema is None else 0.98 * lema + 0.02 * tl
        if a.budget_min and step + 1 == 200:
            rate = 200 / (time.time() - t0); cap = int(rate * a.budget_min * 60)
            if cap < a.steps:
                P(f"budget: {rate:.2f} steps/s -> steps {a.steps} -> {cap}"); a.steps = max(cap, 1000)
        if (step + 1) % 100 == 0:
            P(f"STEP {step + 1}/{a.steps} thumb_bpb_ema {lema:.3f} lr {lr:.2e} samples/s {(step + 1) * a.batch / (time.time() - t0):.0f}")
        if (step + 1) % a.eval_every == 0 or step + 1 == a.steps:
            if main_rank:
                evaluate(step + 1)
            dist.barrier()   # gloo control group (long timeout): the other ranks wait for rank 0's eval
    if main_rank:
        torch.save({"model": ema.state_dict(), "args": vars(a)}, out / "ema-final.pt")
    if dist.on:
        dist.finish()
        if not main_rank:
            return
        fwd = model
    # ---------------- final: samples + CLIP
    fin = {"params": n_params, "steps": a.steps, "evals": None}
    row = [f"a {c} bus on a city street" for c in CE.COLOURS]
    hid = list(CE.HIDDEN_PROMPTS)
    te = np.arange(nvm, len(va)); sel = np.sort(np.random.RandomState(5).choice(te, a.final_n, replace=False))
    tcaps = [cva[i][(i * 7) % len(cva[i])] for i in sel]
    clip = CE.Clip(dev) if a.clip else None
    if clip:
        fin["real_thumb_reference"] = CE.caption_scores(clip, up64(va[sel]), tcaps)
    for cfg in (1.0, 3.0):
        rr = {}
        S = sample(ema, row * a.seeds + hid * a.seeds + tcaps, cfg, dev, seed=1234)
        n1, n2 = len(row) * a.seeds, len(hid) * a.seeds
        np.savez_compressed(out / f"samples-cfg{cfg:g}.npz", thumbs=S, captions=np.array(row * a.seeds + hid * a.seeds + tcaps))
        if clip:
            rp = [(c, "bus") for c in CE.COLOURS] * a.seeds
            seen = [k for k, p in enumerate(rp) if p not in CE.HIDDEN_PAIRS]
            rr["colour_row_seen_acc"] = CE.colour_acc(clip, up64(S[:n1][seen]), [rp[k] for k in seen])["acc"]
            rr["heldout_pairs_colour_acc"] = CE.colour_acc(clip, up64(S[n1:n1 + n2]), list(CE.HIDDEN_PAIRS) * a.seeds)["acc"]
            rr["test_captions"] = CE.caption_scores(clip, up64(S[n1 + n2:]), tcaps)
            rr["real_colour_row_check"] = None
        # pixel-level colour check: mean RGB of the sampled thumbnail per colour prompt (seen colours)
        mean_rgb = S[:n1].reshape(a.seeds, len(row), 64, 3).mean((0, 2))
        rr["mean_rgb_per_colour"] = {c: [round(float(v), 1) for v in mean_rgb[k]] for k, c in enumerate(CE.COLOURS)}
        fin[f"cfg{cfg:g}"] = rr
        P(f"FINAL cfg {cfg:g}: " + json.dumps({k: v for k, v in rr.items() if k != "mean_rgb_per_colour"}))
        P(f"FINAL cfg {cfg:g} mean RGB per colour word: {rr['mean_rgb_per_colour']}")
    if clip:
        P("FINAL real-thumbnail reference: " + json.dumps(fin["real_thumb_reference"]))
    (out / "final.json").write_text(json.dumps(fin, indent=1))
    (out / "exit.txt").write_text("0")
    P("DIAG_DONE")


if __name__ == "__main__":
    main()
