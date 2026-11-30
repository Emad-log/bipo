#!/usr/bin/env python3
"""p4x PILOT kill rules (pre-registered plan, 2026-10-20), as pure functions so they can be
tested on fake curves / logs on CPU. Used by run_p4x_pilot.sh (GPU box), train_p4x.py (K4 in-process) and drive_p4x_pilot.py
(budget projection + cap, Mirror). 2026-10-20, approved the PILOT ONLY (cap $24, no top-up).

  K0 setup     : 2 setup failures -> stop; pilot spend > cap -> stop (driver)
  K1 memory    : 4x bench peak (adjusted to the 33 GB mix store on GPU) > 72 GB at grad-accum 8 -> ga 16 once; still > 72 -> stop
  K2 budget    : (a) pilot projection > cap - reserve -> stop now (driver); (b) full-run projection > $104 -> reported (the full run
                 needs a new decision anyway)
  K3 captions  : 4x S1 gain < 8 bits -> stop; 4x full-stream gain at 12.5% < 0.3 x S1 gain -> stop
  K4 stability : non-finite loss, or train img_bpd > running min + 0.15 for > 1000 steps after warmup -> kill; one retry at 1.25e-4
  K5 params    : at the matched read point (first eval of 16 = step 4,901 = 313,664 imgs; cosine still defined on 5,018,240 imgs =
                 78,410 steps), 4x val bpd <= 1x val bpd - 0.02 (pre-registered 2026-10-20 after an external review; the raw gap is
                 always logged and published). Headline verdict = this bpd gap; K3b is reported beside it, never overrides it.
CLI (box pipeline):  python model/p4x_rules.py k1 BENCH.json MIX_TRAIN_ROWS      -> prints JSON, exit 0 ok / 3 stop
                     python model/p4x_rules.py k3s1 GAIN.json | k3pre GAIN_PRE.json S1_GAIN.json | k5 X1_EVALS X4_EVALS
                     python model/p4x_rules.py k2full SPEND RATE IPS4 ..."""
from __future__ import annotations
import json, math, re, sys
from pathlib import Path

PILOT_CAP = 24.0
MEM_LIMIT_GB = 72.0
S1_MIN_GAIN = 8.0
PRE_GAIN_FRAC = 0.3
BLOWUP_DELTA = 0.15
BLOWUP_STEPS = 1000
K5_MARGIN = 0.02                          # pre-registered for the 313,664-image read (was 0.03 at 627,264)
FULL_RUN_STOP_USD = 104.0
BYTES_PER_IMG = 72 * 72 * 3                 # uint8 72x72 store resident on the GPU (train72)
FULL_PRE_IMAGES = 5_018_240
FULL_FT_IMAGES = 673_408
PILOT_EVALS = 16                          # read at the trainer's first eval of 16 (review 2026-10-20; was first of 8)
PILOT_STEP = 4_901                        # = round(78,410 / 16)
PILOT_IMAGES = 313_664                    # = 64 * 4,901 (NOT 5,018,240/16 = 313,640: that is not an eval step)
S1_STEPS, S1_BATCH = 12_000, 256


def pilot_eval_step(images=FULL_PRE_IMAGES, batch=64, evals=PILOT_EVALS):
    """Exactly the trainer's first eval step (train_t2i_coco.Trainer.eval_steps)."""
    total = max(1, images // batch)
    return max(1, round(total * 1 / evals))


# ---------------------------------------------------------------- K1 memory
def k1_memory(bench, mix_train_rows, limit=MEM_LIMIT_GB):
    """bench: train_p4x bench.json (peak_mem_gb measured WITH the bench data store on GPU, data_gb = that store).
    The real run keeps the full mix store on GPU, so: adjusted = peak - data_gb + mix_rows * 15,552 B."""
    peak = bench.get("peak_mem_gb"); data = bench.get("data_gb") or 0.0
    if peak is None:
        return {"ok": False, "why": "bench has no peak_mem_gb (OOM / crash?)", "bench": bench}
    mix_gb = mix_train_rows * BYTES_PER_IMG / 1e9
    adj = peak - data + mix_gb
    return {"ok": adj <= limit, "peak_bench_gb": peak, "bench_data_gb": round(data, 3), "mix_data_gb": round(mix_gb, 3),
            "adjusted_peak_gb": round(adj, 2), "limit_gb": limit, "grad_accum": bench.get("grad_accum"),
            "img_per_s": bench.get("img_per_s")}


def real_mem(real_dir, mix_train_rows, limit=MEM_LIMIT_GB, allow_missing=False):
    """GPU smoke real-size check (run_p4x_pilot.sh stage 0b): S1 peak from s1-mem.json; 4x / 1x pretrain peak = max MEM line in
    x4.log / x1.log (train + real eval), adjusted to the mix store like K1. ok = all three <= limit (missing peak = not ok on GPU)."""
    d = Path(real_dir); s1 = json.loads((d / "s1" / "s1-mem.json").read_text())
    def arm(tag):
        t = (d / f"{tag}.log").read_text() if (d / f"{tag}.log").exists() else ""
        rows = re.findall(r"^MEM \S+ step \d+ peak_gb ([0-9.]+) data_gb ([0-9.]+)", t, re.M)
        if not rows:
            return {"peak_gb": None, "ok": bool(allow_missing)}
        pk = max(float(r[0]) for r in rows); data = float(rows[-1][1])
        adj = pk - data + mix_train_rows * BYTES_PER_IMG / 1e9
        return {"peak_gb": pk, "data_gb": data, "adjusted_peak_gb": round(adj, 2), "ok": adj <= limit}
    x4, x1 = arm("x4"), arm("x1")
    s1_ok = (s1.get("peak_gb") is None and allow_missing) or (s1.get("peak_gb") is not None and s1["peak_gb"] <= limit)
    return {"ok": bool(s1_ok and x4["ok"] and x1["ok"]), "limit_gb": limit, "s1": s1, "x4": x4, "x1": x1}


# ---------------------------------------------------------------- K3 captions
def k3_s1(gain_bits, need=S1_MIN_GAIN):
    return {"ok": gain_bits is not None and math.isfinite(gain_bits) and gain_bits >= need, "s1_gain_bits": gain_bits, "need": need}


def k3_pre(pre_gain_bits, s1_gain_bits, frac=PRE_GAIN_FRAC):
    need = frac * s1_gain_bits
    return {"ok": pre_gain_bits is not None and math.isfinite(pre_gain_bits) and pre_gain_bits >= need,
            "pre_gain_bits": pre_gain_bits, "s1_gain_bits": s1_gain_bits, "need": round(need, 4)}


# ---------------------------------------------------------------- K4 stability
class BlowupMonitor:
    """Feed (step, train img_bpd) at every log step. Trips on a non-finite value, or when img_bpd stays above running_min + delta for
    MORE than `steps` training steps after warmup (a single dip back under the line resets the excursion)."""

    def __init__(self, warmup, delta=BLOWUP_DELTA, steps=BLOWUP_STEPS):
        self.warmup, self.delta, self.steps = warmup, delta, steps
        self.min = math.inf; self.above_since = None; self.tripped = None

    def update(self, step, bpd):
        if self.tripped:
            return self.tripped
        if bpd is None or not math.isfinite(bpd):
            self.tripped = f"K4 non-finite train img_bpd at step {step}"; return self.tripped
        if step <= self.warmup:
            self.min = min(self.min, bpd); return None
        if bpd > self.min + self.delta:
            if self.above_since is None:
                self.above_since = step
            if step - self.above_since > self.steps:
                self.tripped = (f"K4 blowup: train img_bpd {bpd:.3f} > running min {self.min:.3f} + {self.delta} since step "
                                f"{self.above_since} (> {self.steps} steps, now {step})")
        else:
            self.above_since = None
            self.min = min(self.min, bpd)
        return self.tripped


def k4_from_log(text, warmup):
    """Replay a train log (STEP lines) through the monitor -> trip reason or None."""
    m = BlowupMonitor(warmup)
    for s, b in parse_steps(text):
        r = m.update(s, b)
        if r:
            return r
    if "non-finite loss" in text:
        return "K4 non-finite loss (trainer raised)"
    return None


# ---------------------------------------------------------------- K5 params lever
def last_eval_at(evals_path_or_list, step=None):
    ev = evals_path_or_list
    if isinstance(ev, (str, Path)):
        ev = [json.loads(l) for l in Path(ev).read_text().splitlines() if l.strip()]
    if step is not None:
        ev = [e for e in ev if e["step"] == step]
    return ev[-1] if ev else None


def k5(x1_eval, x4_eval, margin=K5_MARGIN, want_images=PILOT_IMAGES, want_step=PILOT_STEP):
    """Headline pilot verdict. ok = both arms evaluated at EXACTLY the pre-registered read point (step 4,901, 313,664 images: equal
    images and equal optimizer steps, batch 64 both) and 4x val bpd <= 1x val bpd - margin. gap_bpd (1x - 4x, raw) is always reported."""
    if not x1_eval or not x4_eval:
        return {"ok": False, "verdict": "FAIL", "why": "missing eval", "gap_bpd": None, "need_gap": margin,
                "x1": x1_eval and x1_eval.get("bits_per_dim"), "x4": x4_eval and x4_eval.get("bits_per_dim")}
    a, b = float(x1_eval["bits_per_dim"]), float(x4_eval["bits_per_dim"])
    same = x1_eval.get("images_seen") == x4_eval.get("images_seen") == want_images and x1_eval.get("step") == x4_eval.get("step") == want_step
    gap = a - b
    ok = bool(same and math.isfinite(gap) and gap >= margin - 1e-12)
    why = None if same else (f"read point mismatch: x1 step {x1_eval.get('step')} imgs {x1_eval.get('images_seen')}, x4 step "
                             f"{x4_eval.get('step')} imgs {x4_eval.get('images_seen')}, need step {want_step} imgs {want_images}")
    return {"ok": ok, "verdict": "PASS" if ok else "FAIL", "why": why, "x1_val_bpd": a, "x4_val_bpd": b, "gap_bpd": round(gap, 4),
            "need_gap": margin, "matched_images": same, "images_seen": x4_eval.get("images_seen"), "step": x4_eval.get("step"),
            "x1_train_bpd": x1_eval.get("train_bits_per_dim"), "x4_train_bpd": x4_eval.get("train_bits_per_dim")}


# ---------------------------------------------------------------- budget projections
STEP_RE = re.compile(r"^STEP (\d+)/(\d+) .*?img_bpd=([0-9.naninf+-]+).*?img/s=([0-9.]+|None)", re.M)
S1_RE = re.compile(r"^STEP (\d+)/(\d+) thumb_bpb_ema \S+ lr \S+ samples/s (\d+)", re.M)


def parse_steps(text):
    out = []
    for m in STEP_RE.finditer(text or ""):
        try:
            out.append((int(m.group(1)), float(m.group(3))))
        except ValueError:
            out.append((int(m.group(1)), float("nan")))
    return out


def last_rate(text, kind):
    """(step, total, rate) of the newest STEP line. kind 'train' -> img/s, 's1' -> samples/s."""
    rx = S1_RE if kind == "s1" else STEP_RE
    ms = list(rx.finditer(text or ""))
    for m in reversed(ms):
        r = m.group(3) if kind == "s1" else m.group(4)
        if r not in (None, "None"):
            return int(m.group(1)), int(m.group(2)), float(r)
    if ms:
        return int(ms[-1].group(1)), int(ms[-1].group(2)), None
    return None


CKPT_RE = re.compile(r"^CKPT step (\d+) ", re.M)
SAVE_EVERY = 2000                          # train_p4x --save-every in run_p4x_pilot.sh RPRE
K2_N_RATES = 7                             # median of up to this many recent clean windows
K2_TRIP_POLLS = 3                          # K2 trips only after this many consecutive over-budget polls


def robust_rate(text, kind, save_every=SAVE_EVERY, n=K2_N_RATES):
    """(step, total, median_rate, n_used) over the newest `n` CLEAN rate windows (review 2026-10-20 fix 1/4).
    train: a STEP window that contains a ckpt-latest save is dropped (STEP lines at a multiple of save_every, or at a step that has a
    'CKPT step S' line: the save runs inside train_step before that STEP print), as is the first window after a 'RESUMED' line (compile /
    warm-up) and img/s=None. s1: plain median of the newest n samples/s values. None if no STEP line at all."""
    text = text or ""
    if kind == "s1":
        ms = list(S1_RE.finditer(text))
        if not ms:
            return None
        rates = [float(m.group(3)) for m in ms][-n:]
        return int(ms[-1].group(1)), int(ms[-1].group(2)), (_median(rates) if rates else None), len(rates)
    ckpt = {int(x) for x in CKPT_RE.findall(text)}
    out, last, skip_next = [], None, False
    for line in text.splitlines():
        if line.startswith("RESUMED from step"):
            skip_next = True; continue
        m = STEP_RE.match(line)
        if not m:
            continue
        st, tot, r = int(m.group(1)), int(m.group(2)), m.group(4)
        last = (st, tot)
        if skip_next:
            skip_next = False; continue
        if r in (None, "None") or (save_every and st % save_every == 0) or st in ckpt:
            continue
        out.append(float(r))
    if last is None:
        return None
    rates = out[-n:]
    return last[0], last[1], (_median(rates) if rates else None), len(rates)


def _median(xs):
    xs = sorted(xs); k = len(xs)
    return xs[k // 2] if k % 2 else 0.5 * (xs[k // 2 - 1] + xs[k // 2])


class K2Debounce:
    """Trip only after K2_TRIP_POLLS consecutive polls over budget; any poll under budget resets the count."""

    def __init__(self, polls=K2_TRIP_POLLS):
        self.polls, self.n = polls, 0

    def update(self, over):
        self.n = self.n + 1 if over else 0
        return self.n >= self.polls


# default rates when nothing is measured yet (H100 SXM, from plan section 2): 1x sustained 152 img/s, 4x 50 img/s, S1 4x 300 samples/s
DEFAULTS = {"x1_ips": 152.0, "x4_ips": 50.0, "s1_sps": 300.0}
STAGE_OVERHEAD_H = {"s1": 0.10, "x1": 0.10, "x4": 0.20, "tail": 0.35}   # evals / sampling / gain probes, final mirror + destroy


def project_pilot(spend, rate, st, sustain=0.8):
    """Projected TOTAL pilot $ = spend so far + remaining hours x rate. st: dict with
    done: set of finished stages among {"s1","x1","x4"}; s1_step / x1_step / x4_step (current progress); measured rates
    s1_sps / x1_ips / x4_ips (live, from STEP lines) and bench_x1_ips / bench_x4_ips (bench, scaled by `sustain` like 1f 152/195).
    Returns (usd_total, detail)."""
    d = st.get("done", set()); ev = pilot_eval_step()
    def ips(k):
        live = st.get(f"{k}_ips")
        if live:
            return live
        b = st.get(f"bench_{k}_ips")
        return b * sustain if b else DEFAULTS[f"{k}_ips"]
    h = {}
    if "s1" not in d:
        sps = st.get("s1_sps") or DEFAULTS["s1_sps"]
        h["s1"] = (S1_STEPS - st.get("s1_step", 0)) * S1_BATCH / sps / 3600 + STAGE_OVERHEAD_H["s1"]
    for k in ("x1", "x4"):
        if k not in d:
            h[k] = max(0, ev - st.get(f"{k}_step", 0)) * 64 / ips(k) / 3600 + STAGE_OVERHEAD_H[k]
    h["tail"] = STAGE_OVERHEAD_H["tail"]
    rem = sum(h.values())
    return spend + rem * rate, {"remaining_h": {k: round(v, 2) for k, v in h.items()}, "remaining_usd": round(rem * rate, 2),
                                "rate": rate, "ips_x1": round(ips("x1"), 1), "ips_x4": round(ips("x4"), 1)}


def project_full(pilot_spend, rate, x4_ips_sustained, ft_ips=None):
    """K2(b): what the FULL p4x run would cost from here if continued on the same box (pretrain to 5,018,240 + ft + samples + tail)."""
    ft_ips = ft_ips or x4_ips_sustained * 158.5 / 152.3          # 1f: ft ran ~4% faster than pretrain
    h = (FULL_PRE_IMAGES - PILOT_IMAGES) / x4_ips_sustained / 3600 + FULL_FT_IMAGES / ft_ips / 3600 + 0.6 + 0.3
    tot = pilot_spend + h * rate
    return {"full_total_usd": round(tot, 2), "remaining_h": round(h, 2), "stop_if_over": FULL_RUN_STOP_USD,
            "would_stop": tot > FULL_RUN_STOP_USD, "x4_ips": x4_ips_sustained, "rate": rate}


def _main(argv):
    cmd = argv[0]
    if cmd == "realmem":
        r = real_mem(argv[1], int(argv[2]), allow_missing="--allow-missing" in argv); print(json.dumps(r)); return 0 if r["ok"] else 3
    if cmd == "k1":
        r = k1_memory(json.loads(Path(argv[1]).read_text()), int(argv[2]))
    elif cmd == "k3s1":
        r = k3_s1(json.loads(Path(argv[1]).read_text())["gain_vs_shuffled"]["bits"])
    elif cmd == "k3pre":
        r = k3_pre(json.loads(Path(argv[1]).read_text())["gain_vs_shuffled"]["bits"], json.loads(Path(argv[2]).read_text())["gain_vs_shuffled"]["bits"])
    elif cmd == "k5":
        st = pilot_eval_step(); r = k5(last_eval_at(argv[1], st), last_eval_at(argv[2], st)); r["eval_step"] = st
    elif cmd == "k2full":
        r = project_full(float(argv[1]), float(argv[2]), float(argv[3]))
        print(json.dumps(r)); return 0
    elif cmd == "evalstep":
        print(pilot_eval_step()); return 0
    else:
        print(f"unknown {cmd}", file=sys.stderr); return 2
    print(json.dumps(r))
    return 0 if r["ok"] else 3


if __name__ == "__main__":
    sys.exit(_main(sys.argv[1:]))
