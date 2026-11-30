#!/usr/bin/env python3
"""H-Net chunking Stage A trainer (2026-10-29). = train_p4x (same CubTrainer data / loss / evals / EMA / ckpt-latest / halt / K4 /
resume) + --arch hnet-fixed | hnet-learned via hn_arch. --arch hybrid passes through unchanged (arm A), and so does --arch hybblk
(2026-11-24 D: hybrid_block.HybridBlock, built / sampled by train_mb_cub.make_model_any / sample_any).
  --hn JSON     HNetChunkHybrid kwargs (default hn_arch.HN_DEFAULT)
  --hn-alpha A  ratio-loss weight (default 0.3: toy check 2026-10-29, 0.03 let CE pull every image to the min-gap clamp)
Use --no-compile for hnet-learned (the loss hook reads a forward side effect). 2026-11-06: hnet-fixed has no side effect and may
compile (bigrun BR_COMPILE=1); compare img/s only between runs with the same compile setting.
2026-11-05 big-run fixes (all opt-in, defaults keep the old behaviour for run_hn.sh / run_cocob.sh):
  --pick r1|bpd     best-checkpoint rule. bpd (old default) = lowest val_monitor bits/dim. r1 = pick on SAMPLES: CLIP R@1 of the EMA's
                    generations for a FIXED set of val_monitor captions (RandomState(7), --eval-n of them, not test captions, so the final
                    test eval stays clean) at --cfg, averaged over --pick-seeds; every eval within 1 binomial SE of the best mean R@1 is a
                    tie, and ties go to the lowest bits/dim. bpd is still computed and logged at every eval (they can diverge).
  --pick-seeds S    comma list, default 1234,5678 (seed 1234 is the trainer's own eval sample; each extra seed = one more --eval-n batch)
  --cc3m-val N      if the data dir has a cc3m_val split (prep_cc3m.py --cc3m-val), also log val bits/dim + caption gain on its first N
                    rows at every eval (COCO is only 5.6% of the mix; validation used to be COCO-only). Default 128, 0 = off.
  spend cap (env)   MAX_USD (or BR_MAX_USD) + BR_RATE ($/h) + BR_SPEND_DIR/BR_SPEND_SID (bigrun/spend.py ledger) [+ BR_SPENT_USD prior,
                    BR_SPEND_RESERVE_USD]: at every log step, if spent + reserve >= cap -> save ckpt-latest, write OUT/SPEND_CAP.json,
                    stop with exit 6 and NO best.json (best-so-far.json instead), so a re-launch with a higher cap resumes training.
  K3pre (env, 2026-11-06; the p4x mid-run caption check, p4x_rules.k3_pre): BR_K3PRE=stop|report|off, BR_K3PRE_S1 (the front's
                    gain json, gain_mb format), BR_K3PRE_TDD (thumbdiag dir), BR_K3PRE_MBJ (HybridByte shape of the front), BR_K3PRE_AT
                    (fraction of --images, default 0.125), BR_K3PRE_N (default 1000). At the first eval with images_seen >= AT x images,
                    the EMA's caption->thumb gain vs shuffled captions (same probe as gain_mb.py, on the EMA's front copied into a
                    HybridByte, whose front logits are identical) must be >= 0.3 x the S1 front's gain. Result -> OUT/K3PRE.json once.
                    stop + fail -> stop_reason, exit 7, no best.json (a re-launch exits 7 at once; delete K3PRE.json to override)."""
from __future__ import annotations
import json, math, os, sys, time
from pathlib import Path
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))


def _pop(flag, default, typ=str):
    if flag in sys.argv:
        i = sys.argv.index(flag); v = sys.argv[i + 1]; del sys.argv[i:i + 2]; return typ(v)
    return default


HNJ = _pop("--hn", "", str); ALPHA = _pop("--hn-alpha", 0.3, float)
PICK = _pop("--pick", "bpd", str); PICK_SEEDS = [int(x) for x in _pop("--pick-seeds", "1234,5678", str).split(",") if x.strip()]
CC3M_VAL = _pop("--cc3m-val", 128, int)
assert PICK in ("bpd", "r1"), PICK
import numpy as np  # noqa: E402
import torch  # noqa: E402
import train_p4x as P  # noqa: E402  (imports train_mb_cub: pops --arch / --mb-*, and train_t2i_cub: --init / --eval-n)
import hn_arch as HA  # noqa: E402
W, C, B = P.W, P.C, P.B
HN = dict(HA.HN_DEFAULT, **(json.loads(HNJ) if HNJ else {}))
HA.install(W, W.ARCH, HN, ALPHA)
sys.path.insert(0, str(HERE.parent / "bigrun"))
import spend as SP  # noqa: E402
import p4x_rules as R  # noqa: E402
import coco_eval as CE  # noqa: E402
from t2i_sampling import generate_ext  # noqa: E402
import eval_guard as EG  # noqa: E402  (2026-11-14 r2: SIGTERM -> EvalAbort mid-eval, BR_EVAL_TIMEOUT_S -> pick r1 None)
SPEND_EXIT = 6
K3PRE_EXIT = 7
BPDGUARD_EXIT = 8


def k3pre_gain(ema, mbj, tdd, n, dev, arch):
    """gain_mb.py's probe on the EMA's FRONT: bits per 8x8 thumb, own vs shuffled caption (and vs empty). Arm A (hybrid) is probed
    as-is; hnet arms are probed through a HybridByte that gets the EMA's f_emb / f_head / g_blocks / g_norm and g_pos rows 0..NF-1
    (the inverse of hn_warm's copy, so front logits are identical; the HybridByte image path is never used by a 321-byte input).
    2026-11-24 D: hybblk is probed as-is too. thumb_bits feeds T = 320 bytes (caption + SEP + thumbnail minus the last byte), and
    HybridBlock.forward runs its flat front only for T <= 321 (f_emb + g_pos[:T] -> g_blocks -> g_norm -> f_head: the same front
    logits as the S1 HybridByte it was warmed from; the 48-byte image path is never touched). A T in 322..12,608 would assert."""
    import hybrid_byte as HBY, train_thumbdiag as TD
    if str(arch).startswith("hnet"):
        fm = HBY.HybridByte(12610, **mbj)
        keep = ("f_emb.", "f_head.", "g_blocks.", "g_norm.")
        sd = {k: v.detach().float() for k, v in ema.state_dict().items() if k.startswith(keep)}
        gp = fm.g_pos.weight.detach().clone(); src = ema.state_dict()["g_pos.weight"].float(); gp[:src.shape[0]] = src; sd["g_pos.weight"] = gp
        miss, unexp = fm.load_state_dict(sd, strict=False)
        assert not unexp and not [k for k in miss if k.startswith(keep + ("g_pos.",))], (unexp, miss)
        fm.to(dev).eval()
    else:
        fm = ema
    was = fm.training; fm.eval()
    z = np.load(Path(tdd) / "thumbs.npz"); cva = json.loads((Path(tdd) / "caps.json").read_text())["val"]
    n = min(n, len(cva)); ev = np.arange(n); caps = [cva[i][(i * 7) % len(cva[i])] for i in ev]; th = z["val"][ev]; perm = CE.derange(n, 10)
    own = TD.thumb_bits(fm, caps, th, dev, bs=100); sh = TD.thumb_bits(fm, [caps[k] for k in perm], th, dev, bs=100)
    nul = TD.thumb_bits(fm, [""] * n, th, dev, bs=100)
    fm.train(was)
    return {"n": n, "gain_vs_shuffled": TD.paired(sh - own), "gain_vs_null": TD.paired(nul - own), "own_bits_per_thumb": float(own.mean())}


class HnTrainer(P.P4xTrainer):
    """P4xTrainer + sample-based checkpoint pick, CC3M val slice, spend cap (2026-11-05)."""
    def __init__(self, a):
        super().__init__(a)
        self.cap = SP.Cap.from_env(min_gpus=self.dist.world)   # 2026-11-10: $/h = BR_RATE x max(BR_NGPU, world size)
        e = os.environ; self.k3 = e.get("BR_K3PRE", "off")
        if self.k3 != "off" and not (e.get("BR_K3PRE_S1") and e.get("BR_K3PRE_TDD") and e.get("BR_K3PRE_MBJ")):
            print("K3PRE_WARN BR_K3PRE set but BR_K3PRE_S1 / BR_K3PRE_TDD / BR_K3PRE_MBJ missing: K3pre off", flush=True); self.k3 = "off"
        self.k3_at = int(float(e.get("BR_K3PRE_AT", "0.125")) * a.images); self.k3_n = int(e.get("BR_K3PRE_N", "1000"))
        self.k3_stopped = False
        self.bpd_stopped = False
        if PICK == "r1":   # fixed val_monitor caption set for the pick (the trainer's default eval set is drawn from TEST)
            vm = np.asarray(self.data.splits["val_monitor"])
            self.ev_test = np.sort(np.random.RandomState(7).choice(vm, min(len(self.ev_test), len(vm)), replace=False))
            self.ev_caps = [self.data.val_caption(int(i)) for i in self.ev_test]
        cv = self.data.splits.get("cc3m_val")
        self.cc3m_sel = np.asarray(cv[:CC3M_VAL]) if (cv is not None and CC3M_VAL > 0 and len(cv)) else None
        if cv is None and CC3M_VAL > 0:
            print("PICK_WARN no cc3m_val split in the data dir (COCO-only data, or a mix built before 2026-11-05): CC3M val slice off", flush=True)
        print(f"PICK rule={PICK} seeds={PICK_SEEDS if PICK == 'r1' else '-'} n_caps={len(self.ev_caps)} cfg={a.cfg} "
              f"cc3m_val={0 if self.cc3m_sel is None else len(self.cc3m_sel)} spend_cap={self.cap.describe()} "
              f"k3pre={self.k3}{'' if self.k3 == 'off' else f' at>={self.k3_at} imgs n={self.k3_n}'}", flush=True)

    @torch.no_grad()
    def evaluate(self):
        res = super().evaluate()
        a = self.a; ex = {"step": res["step"]}; t0 = time.time()
        # 2026-11-14 r2: the base eval already wrote its snapshot + checkpoint + evals row. A SIGTERM below drops only these extras
        # (pick_best then falls back to the seed-1234 R@1 of that eval); the deadline restarts for the extra seeds.
        EG.start(EG.default_timeout(self.cuda))
        try:
            r = self._evaluate_extra(res, a, ex, t0)
            self._prune_ema()
            return r
        except EG.EvalAbort as e:
            print(f"EVAL_ABORTED step {self.step} (pick extras): {e}; base eval row kept", flush=True)
            raise
        finally:
            EG.stop()
            if self.cuda:
                B.set_sdpa(a.sdpa)

    def _prune_ema(self):
        """2026-11-24 (1B run) BR_KEEP_EMA=bestlast with BR_PICK=bpd: after every eval keep only the EMA snapshot that pick_best would
        choose NOW (lowest val bits/dim among evals that passed the copy gate, same rule) and the newest one; delete the rest. pick_best's
        final choice is always one of those two (a later eval either beats the best-so-far or not), so best.json never points at a
        deleted file, and the relay / final mirror stay at <= 2 snapshots (~2 GB each at 1B). Default (unset): keep every snapshot."""
        if os.environ.get("BR_KEEP_EMA", "") != "bestlast" or PICK != "bpd" or not self.evals:
            return
        ok = [e for e in self.evals if e.get("copy_gate_pass", True)] or self.evals
        keep = {f"ema-step{min(ok, key=lambda e: e['bits_per_dim'])['step']:07d}.pt", f"ema-step{self.evals[-1]['step']:07d}.pt"}
        gone = []
        for f in sorted(self.out.glob("ema-step*.pt")):
            if f.name not in keep:
                f.unlink(); gone.append(f.name)
        if gone:
            with (self.out / "EMA-PRUNED.txt").open("a") as fh:
                fh.write(f"{C.now_iso()} step {self.step}: kept {sorted(keep)} deleted {gone}\n")
            print(f"EMA_PRUNE kept {sorted(keep)} deleted {gone}", flush=True)

    def _evaluate_extra(self, res, a, ex, t0):
        if self.cuda:
            B.set_sdpa("auto")
        if PICK == "r1":
            r1s = [res["caption"]["r1"]] if PICK_SEEDS and PICK_SEEDS[0] == 1234 else []
            for sd in (PICK_SEEDS[1:] if r1s else PICK_SEEDS):
                try:
                    im, _ = generate_ext(self.ema, self.ev_caps, a.cfg, self.dev, sd, a.thumb, rows=EG.rows(self.cuda))
                except EG.EvalTimeout as e:
                    print(f"EVAL_TIMEOUT step {self.step} pick seed {sd}: {e}; that seed's R@1 = None", flush=True)
                    ex["pick_timeout"] = str(e); r1s.append(None); continue
                EG.check("pick clip")
                r1s.append(CE.caption_scores(self.clip(), im, self.ev_caps)["r1"])
            ok = [x for x in r1s if x is not None]           # caption_scores gives None when n is too small (CPU smoke)
            ex["pick"] = {"r1_mean": float(np.mean(ok)) if ok else None, "r1_per_seed": r1s, "seeds": PICK_SEEDS, "n_caps": len(self.ev_caps),
                          "split": "val_monitor", "cfg": a.cfg}
        EG.check("before cc3m val")
        if self.cc3m_sel is not None:
            d = self.data; v72, cv = d.val72, d.cap_val
            d.val72, d.cap_val = d.train72, d.cap_train          # same trick CubTrainer uses for its train-bpd slice
            try:
                ig = CE.info_gain(self.ema, d, self.cc3m_sel, self.dev, a.eval_bs, thumb=a.thumb)
            finally:
                d.val72, d.cap_val = v72, cv
            ex["cc3m_val"] = {"bits_per_dim": ig["image_bits_per_dim"], "gain_bits_null": ig["gain_bits_null"],
                              "gain_bits_shuffled": ig["gain_bits_shuffled"], "n": ig["n"]}
        if self.cuda:
            B.set_sdpa(a.sdpa)
        EG.check("before k3pre")
        if self.k3 != "off" and self.images_seen >= self.k3_at and not (self.out / "K3PRE.json").exists():
            e = os.environ; g = k3pre_gain(self.ema, json.loads(e["BR_K3PRE_MBJ"]), e["BR_K3PRE_TDD"], self.k3_n, self.dev, W.ARCH)
            s1 = json.loads(Path(e["BR_K3PRE_S1"]).read_text())["gain_vs_shuffled"]["bits"]
            r = R.k3_pre(g["gain_vs_shuffled"]["bits"], s1)
            r.update(step=self.step, images_seen=self.images_seen, mode=self.k3, probe=g, time=C.now_iso(),
                     rule="EMA caption->thumb gain vs shuffled >= 0.3 x S1 front gain (p4x K3b)")
            C.atomic_json(self.out / "K3PRE.json", r); ex["k3pre"] = {k: r[k] for k in ("ok", "pre_gain_bits", "s1_gain_bits", "need")}
            print(f"K3PRE {'PASS' if r['ok'] else 'FAIL'} step {self.step} images {self.images_seen}: gain {r['pre_gain_bits']:.2f} bits vs "
                  f"need {r['need']:.2f} (0.3 x S1 {s1:.2f}) mode={self.k3}", flush=True)
            if not r["ok"] and self.k3 == "stop" and not self.stop_reason:
                self.stop_reason = f"K3PRE caption gain {r['pre_gain_bits']:.2f} < {r['need']:.2f} bits"; self.k3_stopped = True
        # 2026-11-22 M run: pre-registered early bpd guard (the plan section 10). BR_BPD_GUARD="STEP:MAX_BPD[:stop|report]": at the first eval
        # with step >= STEP, COCO val bpd (this eval's bits_per_dim) must be <= MAX_BPD (c3's value at the same step), else stop like K3pre.
        gd = os.environ.get("BR_BPD_GUARD", "")
        if gd and not (self.out / "BPDGUARD.json").exists():
            gp = gd.split(":"); gstep, gmax, gmode = int(gp[0]), float(gp[1]), (gp[2] if len(gp) > 2 else "stop")
            if self.step >= gstep:
                okg = bool(res["bits_per_dim"] <= gmax)
                C.atomic_json(self.out / "BPDGUARD.json", {"ok": okg, "mode": gmode, "step": self.step, "images_seen": self.images_seen,
                                                           "bits_per_dim": res["bits_per_dim"], "max_bpd": gmax, "guard_step": gstep, "time": C.now_iso(),
                                                           "rule": "COCO val bpd at the first eval >= guard step must be <= c3's at that step"})
                ex["bpd_guard"] = {"ok": okg, "bpd": res["bits_per_dim"], "max": gmax}
                print(f"BPDGUARD {'PASS' if okg else 'FAIL'} step {self.step}: coco val bpd {res['bits_per_dim']:.4f} vs max {gmax:.4f} mode={gmode}", flush=True)
                if not okg and gmode == "stop" and not self.stop_reason:
                    self.stop_reason = f"BPDGUARD bpd {res['bits_per_dim']:.4f} > {gmax:.4f} at step {self.step}"; self.bpd_stopped = True
        ex["seconds"] = round(time.time() - t0, 1)
        res.update(ex)
        with (self.out / "evals-extra.jsonl").open("a") as fh:
            fh.write(json.dumps(ex) + "\n")
        f3 = lambda x: "na" if x is None else f"{x:.4f}"  # noqa: E731
        print(f"EVAL_EXTRA step {res['step']} coco_val_bpd {res['bits_per_dim']:.4f} cc3m_val_bpd {f3((ex.get('cc3m_val') or {}).get('bits_per_dim'))} "
              f"pick_r1 {f3((ex.get('pick') or {}).get('r1_mean'))} ({ex['seconds']}s)", flush=True)
        return res

    def train_step(self):
        tot = super().train_step()
        if self.cap.on and self.step % self.a.log_every == 0 and not self.stop_reason and self.is_main():   # DDP: rank 0 decides, sync_stop tells all
            usd = self.cap.spent_usd()
            if usd + self.cap.reserve >= self.cap.max_usd:
                self.save("block")                                # BEFORE stop_reason is set: a later resume must keep training
                why = f"spend cap: spent ${usd:.2f} + reserve ${self.cap.reserve:.2f} >= MAX_USD ${self.cap.max_usd:.2f}"
                C.atomic_json(self.out / "SPEND_CAP.json", {"reason": why, "step": self.step, "images_seen": self.images_seen,
                                                            "spent_usd": round(usd, 3), "max_usd": self.cap.max_usd, "time": C.now_iso()})
                print(f"SPEND_CAP step {self.step} images {self.images_seen}: {why} (ckpt-latest saved)", flush=True)
                self.stop_reason = why; self.spend_stopped = True
        return tot


def merge_extra(out, evals):
    p = out / "evals-extra.jsonl"
    if not p.exists():
        return evals
    ex = {}
    for l in p.read_text().splitlines():
        if l.strip():
            e = json.loads(l); ex[e["step"]] = e
    for e in evals:
        for k, v in ex.get(e["step"], {}).items():
            e.setdefault(k, v)
    return evals


def pick_best(pool):
    """r1: highest mean R@1 over the pick seeds; evals within 1 binomial SE of the best are ties -> lowest bits/dim. bpd: lowest bits/dim."""
    if PICK == "bpd":
        return min(pool, key=lambda e: e["bits_per_dim"]), "lowest val_monitor bits/dim among evals that passed the copy gate (pre-registered)"
    def r1(e):
        pk = e.get("pick") or {}
        v = pk.get("r1_mean") if pk.get("r1_mean") is not None else (e.get("caption") or {}).get("r1")
        return 0.0 if v is None else v
    top = max(pool, key=r1); n = max(1, ((top.get("pick") or {}).get("n_caps") or 64) * len((top.get("pick") or {}).get("seeds") or [1]))
    p = r1(top); se = math.sqrt(max(p * (1 - p), 1e-9) / n)
    tied = [e for e in pool if r1(e) >= p - se]
    best = min(tied, key=lambda e: e["bits_per_dim"])
    return best, (f"samples: highest mean CLIP R@1 (val_monitor captions, cfg {(top.get('pick') or {}).get('cfg')}, seeds {PICK_SEEDS}); "
                  f"evals within 1 SE ({se:.3f}) of the best ({p:.3f}) tie -> lowest bits/dim. Copy gate first. bpd logged.")


def main():
    a = B.parse()
    if W.ARCH == "hnet-learned" and getattr(a, "compile", False):   # 2026-11-06: hnet-fixed may compile (no forward side effect)
        raise SystemExit("hnet-learned needs --no-compile (the ratio-loss hook reads a forward side effect)")
    a.arch = W.ARCH
    # 2026-11-24 D: W.MB_ARCHS includes hybblk. a.mb goes into settings_t2i of every EMA snapshot / ckpt-latest; mb_final.load needs it
    a.mb = HN if W.ARCH.startswith("hnet") else (W.MB if W.ARCH in W.MB_ARCHS else None)
    a.hn_alpha = ALPHA if W.ARCH.startswith("hnet") else None
    a.p4x = {"halt_images": P.HALT, "save_every": P.SAVE_EVERY, "k4_warmup": P.K4_WARMUP}
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    for f, code in (("K4.json", 4), ("KC.json", 5)):
        if (out / f).exists() and not P.BENCH:
            print(f"{f[:2]} stop (earlier attempt): {(out / f).read_text().strip()[:300]}", flush=True); (out / "exit.txt").write_text(f"{code}\n"); return code
    bgf = out / "BPDGUARD.json"
    if bgf.exists() and not P.BENCH:
        bgj = json.loads(bgf.read_text())
        if not bgj.get("ok", True) and bgj.get("mode") == "stop":
            print(f"BPDGUARD stop (earlier attempt): {bgf.read_text().strip()[:300]}", flush=True); (out / "exit.txt").write_text(f"{BPDGUARD_EXIT}\n"); return BPDGUARD_EXIT
    k3f = out / "K3PRE.json"
    if k3f.exists() and not P.BENCH:
        k3j = json.loads(k3f.read_text())
        if not k3j.get("ok", True) and k3j.get("mode") == "stop":
            print(f"K3PRE stop (earlier attempt): {k3f.read_text().strip()[:300]}", flush=True); (out / "exit.txt").write_text(f"{K3PRE_EXIT}\n"); return K3PRE_EXIT
    tr = HnTrainer(a); HA.TRAINER = tr
    if tr.dist.on:   # 2026-11-10: rank 0's resume decisions (it reads the real OUT dir) win on every rank
        st = tr.dist.bcast({"stop_reason": tr.stop_reason, "need_halt_eval": tr.need_halt_eval,
                            "need_step_eval": getattr(tr, "need_step_eval", False)})   # 2026-11-14 r2
        tr.stop_reason, tr.need_halt_eval, tr.need_step_eval = st["stop_reason"], st["need_halt_eval"], st["need_step_eval"]
    print(f"ARCH {W.ARCH} params {tr.n_params} seq {tr.layout.seq} mb {json.dumps(a.mb)} alpha {a.hn_alpha} grad_accum {a.grad_accum} lr {a.lr}", flush=True)
    if P.BENCH:
        tr.bench(P.BENCH); tr.dist.finish(); return 0
    t0 = time.time()
    if tr.need_halt_eval:
        if tr.is_main():
            tr.evaluate()
        tr.sync_stop()
    if not tr.stop_reason:
        tr.run()
    else:
        print("STOPPED " + tr.stop_reason + " (resume: no training)", flush=True)
    tr.ckpt_flush()   # 2026-11-14: rank 0's in-flight async save lands before best.json / exit
    if not tr.is_main():   # DDP rank > 0: training is over (same step as rank 0); rank 0 alone writes best.json / exit.txt
        tr.dist.finish(); return 0
    for f, code in (("K4.json", 4), ("KC.json", 5)):
        if (out / f).exists():
            print(f"{f[:2]} stop: no best.json", flush=True); (out / "exit.txt").write_text(f"{code}\n"); return code
    if tr.k3_stopped:
        print("K3PRE stop: no best.json", flush=True); (out / "exit.txt").write_text(f"{K3PRE_EXIT}\n"); return K3PRE_EXIT
    if tr.bpd_stopped:
        print("BPDGUARD stop: no best.json", flush=True); (out / "exit.txt").write_text(f"{BPDGUARD_EXIT}\n"); return BPDGUARD_EXIT
    evals = merge_extra(out, tr.evals)
    ok = [e for e in evals if e.get("copy_gate_pass", True)]
    pool = ok or evals
    capped = getattr(tr, "spend_stopped", False)
    if not pool:
        print("NO_EVALS: no best checkpoint" + (" (spend cap before the first eval)" if capped else ""), flush=True)
        (out / "exit.txt").write_text(f"{SPEND_EXIT if capped else 1}\n"); return SPEND_EXIT if capped else 1
    best, rule = pick_best(pool)
    row = {"step": best["step"], "bits_per_dim": best["bits_per_dim"], "ckpt": str(out / f"ema-step{best['step']:07d}.pt"),
           "arch": W.ARCH, "params": tr.n_params, "train_seconds": round(time.time() - t0, 1),
           "images_seen": best.get("images_seen"), "stop_reason": tr.stop_reason, "pick": best.get("pick"), "pick_rule": PICK,
           "cc3m_val": best.get("cc3m_val"), "rule": rule, "no_eval_passed_gate": not ok, "time": C.now_iso(),
           "all_evals": [{"step": e["step"], "bpd": e["bits_per_dim"], "r1": (e.get("pick") or {}).get("r1_mean", (e.get("caption") or {}).get("r1")),
                          "cc3m_bpd": (e.get("cc3m_val") or {}).get("bits_per_dim")} for e in evals]}
    if capped:   # not best.json: the pipeline treats best.json as "training finished" and would skip a resume with a higher cap
        C.atomic_json(out / "best-so-far.json", row)
        print("BEST_SO_FAR", best["step"], best["bits_per_dim"], "(spend cap)", flush=True)
        (out / "exit.txt").write_text(f"{SPEND_EXIT}\n"); return SPEND_EXIT
    C.atomic_json(out / "best.json", row)
    print("BEST", best["step"], best["bits_per_dim"], f"pick={PICK}", (best.get("pick") or {}).get("r1_mean"), flush=True)
    (out / "exit.txt").write_text("0\n")
    return 0


def _main():
    rc = main()
    from ddp_util import get as _dget
    _dget().finish()          # no-op on 1 GPU; under DDP rank 0 meets the others' final barrier after writing its results
    return rc


if __name__ == "__main__":
    sys.exit(_main())
