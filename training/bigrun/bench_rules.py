#!/usr/bin/env python3
"""Pre-registered decision rules for the 3 approved benches (written 2026-11-06, BEFORE any bench ran; do not move the bars after).
All numbers below are from stored results of earlier runs. One training seed per arm on the
mix is a hint, not a result (run rule 6).

bench1  B with 1D positions vs the locked B-2D, CUB Stage A, seeds 17 + 18, per-image image bpd on the same 500 val_monitor images.
        Locked B-2D: s17 3.44198, s18 3.45310 (seed gap 0.0111). Locked A: s17 3.48123, s18 3.48242. B-2D minus A: -0.0392 / -0.0293.
        d_s = mean_i(B1D_s - B2D_s) (paired per image when the B-2D per-image file is given, else difference of means).
        POS_OK       mean_s d_s <= +0.011 (B-2D's own seed gap) and every d_s <= +0.020
                     -> B-1D is as good as B-2D on bpd: the big run can use BR_POS=1d (the generic-positions claim)
        POS_COSTS    mean_s d_s > +0.011
                     -> part of B's bpd edge comes from the 2D positions; the operator picks: 1D anyway (claim stays generic) or 2D (labeled)
        and, beside it, the A comparison (the confound in brief sec 9.9):
        B1D_BEATS_A  every seed: B1D_s - A_s <= -0.020 (the Stage A margin)   -> the B-vs-A gain survives without 2D positions
        B1D_TIES_A   otherwise                                                -> the B-vs-A gain was mostly 2D positions
bench2  B vs A on the COCO+CC3M mix, b87, same front, seed 17, read at the halt eval (313,664 images), COCO val_monitor bpd (+ cc3m_val
        bpd beside it). p4x 1x (A, full mix, compiled, LR 4e-4, dropout 0) read 3.4128 there.
        B_WINS       B - A <= -0.020 on COCO val bpd                   -> arm B for the big run
        B_AHEAD      -0.020 < B - A < 0                               -> B ahead but under the bar: cost decides (A compiles: ~2x img/s)
        A_WINS       B - A >= 0                                       -> arm A for the big run
        A_SANITY     |A - 3.4128| > 0.03 -> flag (15% subset vs the p4x full mix; a large gap means a pipeline difference)
bench3  b300 speed/memory on one H100, uncompiled (+ compiled if run). cost per 1M images = rate / img_s / 3600 * 1e6 * 1.10.
        FITS         bench peak_mem_gb + 33 GB mix store (minus the COCO-only store already in the peak) <= 72 GB (p4x K1 limit)
        NO_FIT       otherwise -> the store must move to pinned CPU memory before the big run (code change, not in this bundle)
        The run size is the operator's call on the printed $ table (20M images and 64px-only options).
  python bigrun/bench_rules.py bench1 --new 17=A.npz 18=B.npz [--ref 17=REF.npz 18=REF.npz] [--out V.json]
  python bigrun/bench_rules.py bench2 --b RUN_B --a RUN_A [--out V.json]          (run dirs of run_bigrun.sh, BR_STAGE=full, halted)
  python bigrun/bench_rules.py bench3 --runs RUN [RUN_COMPILED] --rate 2.0 [--out V.json]"""
from __future__ import annotations
import argparse, json, math, statistics, sys
from pathlib import Path
import numpy as np

B2D = {17: 3.44198, 18: 3.45310}; A_CUB = {17: 3.48123, 18: 3.48242}; SEED_GAP_B = 0.011; STAGEA_MARGIN = 0.020
P4X_1X = 3.4128; B2_MARGIN = 0.020; MEM_LIMIT = 72.0; MIX_GB = 33.0; OVERHEAD = 1.10


def kv(xs):
    return {int(k): v for k, v in (x.split("=", 1) for x in (xs or []))}


def paired(a, b):
    d = np.asarray(a, np.float64) - np.asarray(b, np.float64); se = d.std(ddof=1) / math.sqrt(len(d))
    return {"mean": float(d.mean()), "lo95": float(d.mean() - 1.96 * se), "hi95": float(d.mean() + 1.96 * se), "n": int(len(d))}


def bench1(a):
    new, ref = kv(a.new), kv(a.ref); r = {"bench": 1, "seeds": {}}
    for s, f in sorted(new.items()):
        z = np.load(f); m = float(z["bpd"].mean()); row = {"b1d_mean_bpd": m, "n": int(len(z["bpd"]))}
        if s in ref:
            zr = np.load(ref[s]); assert np.array_equal(z["idx"], zr["idx"]), "different images"; row["d_vs_b2d"] = paired(z["bpd"], zr["bpd"])
            d = row["d_vs_b2d"]["mean"]
        else:
            d = m - B2D[s]; row["d_vs_b2d"] = {"mean": d, "note": "difference of stored means (no per-image ref given)"}
        row["d_vs_a"] = m - A_CUB[s]; r["seeds"][s] = row
    ds = [v["d_vs_b2d"]["mean"] for v in r["seeds"].values()]; da = [v["d_vs_a"] for v in r["seeds"].values()]
    md = statistics.mean(ds)
    r["pos"] = "POS_OK" if (md <= SEED_GAP_B and max(ds) <= 0.020) else "POS_COSTS"
    r["vs_a"] = "B1D_BEATS_A" if max(da) <= -STAGEA_MARGIN else "B1D_TIES_A"
    r["mean_d_vs_b2d"] = md; r["mean_d_vs_a"] = statistics.mean(da)
    r["meaning"] = {"POS_OK": "B-1D matches B-2D within B's seed gap: use BR_POS=1d", "POS_COSTS": "2D positions carry part of B's edge: the operator picks 1d or 2d",
                    "B1D_BEATS_A": "B's gain over A survives without 2D positions", "B1D_TIES_A": "B's gain over A was mostly the 2D positions"}
    return r


def halt_eval(run):
    d = Path(run) / "train"; bj = json.loads((d / "best.json").read_text())
    ex = {}
    p = d / "evals-extra.jsonl"
    if p.exists():
        for l in p.read_text().splitlines():
            if l.strip():
                e = json.loads(l); ex[e["step"]] = e
    return {"step": bj["step"], "images_seen": bj.get("images_seen"), "coco_val_bpd": bj["bits_per_dim"],
            "cc3m_val_bpd": (ex.get(bj["step"], {}).get("cc3m_val") or {}).get("bits_per_dim"), "k3pre": ex.get(bj["step"], {}).get("k3pre")}


def bench2(a):
    B, A = halt_eval(a.b), halt_eval(a.a); d = B["coco_val_bpd"] - A["coco_val_bpd"]
    v = "B_WINS" if d <= -B2_MARGIN else ("B_AHEAD" if d < 0 else "A_WINS")
    r = {"bench": 2, "B": B, "A": A, "b_minus_a_coco": d, "verdict": v, "a_vs_p4x_1x": A["coco_val_bpd"] - P4X_1X,
         "a_sanity": "OK" if abs(A["coco_val_bpd"] - P4X_1X) <= 0.03 else "FLAG",
         "b_minus_a_cc3m": (B["cc3m_val_bpd"] - A["cc3m_val_bpd"]) if (B["cc3m_val_bpd"] is not None and A["cc3m_val_bpd"] is not None) else None,
         "note": "1 training seed per arm: a hint, not a result"}
    return r


def bench3(a):
    r = {"bench": 3, "runs": []}
    for run in a.runs:
        bs = [json.loads(p.read_text()) for p in sorted(Path(run).glob("bench-[0-9].json"))]
        ips = statistics.median(b["img_per_s"] for b in bs); peak = max(b.get("peak_mem_gb") or 0 for b in bs); dgb = bs[0].get("data_gb") or 0
        ws = int(bs[0].get("world_size") or 1)   # 2026-11-10 DDP bench: img/s is the whole job, peak is per GPU (rank 0), $ = rate x ws
        mix_peak = peak - dgb + MIX_GB; per_m = a.rate * ws / (ips * 3600) * 1e6 * OVERHEAD
        r["runs"].append({"run": Path(run).name, "img_s_median": ips, "world_size": ws, "peak_mem_gb": peak, "data_gb_in_peak": dgb, "peak_with_mix_store_gb": mix_peak,
                          "fit": "FITS" if mix_peak <= MEM_LIMIT else "NO_FIT", "usd_per_M_images": per_m,
                          "usd_20M": per_m * 20, "days_20M": 20e6 / ips / 86400 * OVERHEAD, "days_20M_1gpu": 20e6 / ips / 86400 * OVERHEAD * ws if ws == 1 else None})
    return r


def main(argv=None):
    ap = argparse.ArgumentParser(); ap.add_argument("cmd", choices=["bench1", "bench2", "bench3"])
    ap.add_argument("--new", nargs="*"); ap.add_argument("--ref", nargs="*"); ap.add_argument("--b"); ap.add_argument("--a")
    ap.add_argument("--runs", nargs="*"); ap.add_argument("--rate", type=float, default=2.0); ap.add_argument("--out")
    a = ap.parse_args(argv)
    r = {"bench1": bench1, "bench2": bench2, "bench3": bench3}[a.cmd](a)
    if a.out:
        Path(a.out).write_text(json.dumps(r, indent=1))
    print("BENCH_RULES " + json.dumps(r))
    return 0


if __name__ == "__main__":
    sys.exit(main())
