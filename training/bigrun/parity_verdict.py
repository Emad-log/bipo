#!/usr/bin/env python3
"""Verdict for vm/parity.sh (bigpatch, 2026-11-21). Thresholds are FROZEN here before any GPU is rented.
  python3 bigrun/parity_verdict.py PARITY_OUT_DIR NGPU      -> prints a table, writes verdict.json, exit 0 = all HARD checks pass
HARD (any fail = no multi-GPU main run; 1-GPU fallback only):
  D1 data: at every traced step the union of the N ranks' batch rows == the 1-GPU batch rows (exact), ranks disjoint
  D2 step-1 global loss |ws1 - wsN| <= 2e-3 x |ws1|           (same init, same rows; bf16 / reduction order only)
  D3 parameter checksum after step 1: |ws1 - wsN| <= 1e-3 x |ws1|
  D4 mean loss over the last 50 steps (251-300): |ws1 - wsN| <= 1.0% of ws1;  D5 every 10-step mean within 3%
  D6 all traced losses finite on both legs
  E1 SIGTERM to the process group -> exit 143 + PREEMPTED.json + a durable periodic ckpt;  E2 resume rc 0, first logged step after the durable step (<= +10)
  M1 every size picked for the main run: projected peak = peak_mem_gb - data_gb + 32.67 (mix store) <= 0.92 x GPU memory
REPORTED (inputs to the size / platform rule in the plan, not pass/fail): img/s per size on 1 GPU, N-GPU img/s and scaling efficiency
  (C / (N x A) from the 15-step benches, and from the 300-step parity legs = the number the decision rule uses), the measured-GPU / B200 speed ratio from b87 (c3: 246.2 img/s on 1 B200, compiled, ga 4), sampling img/s for bp768."""
from __future__ import annotations
import glob, json, math, statistics as S, sys
from pathlib import Path

C3_B200_IPS = 246.2
MIX_DATA_GB = 32.667
GPU_MEM_GB = {"B200": 179.0, "H200": 140.0, "H100": 79.6}
SIZES = ["b87", "bp512", "bp640", "bp768", "bp768x8", "bp1152", "M"]


def bench(d):
    fs = sorted(glob.glob(f"{d}/bench-[123].json"))
    if not fs:
        return None
    b = [json.load(open(f)) for f in fs]
    return {"img_per_s": S.median(x["img_per_s"] for x in b), "peak_mem_gb": max((x.get("peak_mem_gb") or 0) for x in b),
            "data_gb": b[0].get("data_gb") or 0, "gpu": b[0].get("gpu"), "params": b[0].get("params"), "ga": b[0].get("grad_accum"),
            "world": b[0].get("world_size", 1), "n": len(b)}


def trace(d):
    out = {}
    for f in sorted(Path(d).glob("rank*.jsonl")):
        for l in f.read_text().splitlines():
            if l.strip():
                r = json.loads(l); out.setdefault(r["step"], {})[r["rank"]] = r
    return out


def main():
    o, n = Path(sys.argv[1]), int(sys.argv[2])
    V = {"hard": {}, "reported": {}}
    H = V["hard"]; R = V["reported"]
    # ---- D
    t1, tn = trace(o / "D-ws1-trace"), trace(o / f"D-ws{n}-trace")
    steps = sorted(set(t1) & set(tn))
    if steps:
        d1 = all(sorted(sum((tn[s][r]["idx"] for r in sorted(tn[s])), [])) == sorted(t1[s][0]["idx"]) and len(tn[s]) == n
                 and len(set(sum((tn[s][r]["idx"] for r in tn[s]), []))) == len(sum((tn[s][r]["idx"] for r in tn[s]), [])) for s in steps)
        l1 = {s: t1[s][0]["loss"] for s in steps}; ln = {s: tn[s][0]["loss"] for s in steps}
        s0 = steps[0]
        H["D1_rows_equal"] = d1
        H["D2_step1_loss"] = abs(l1[s0] - ln[s0]) <= 2e-3 * abs(l1[s0]); R["step1_loss"] = [l1[s0], ln[s0]]
        p1, pn = t1[s0][0]["psum"], tn[s0][0]["psum"]
        H["D3_step1_psum"] = abs(p1 - pn) <= 1e-3 * max(1e-12, abs(p1)); R["step1_psum_rel"] = abs(p1 - pn) / max(1e-12, abs(p1))
        last = [s for s in steps if s > steps[-1] - 50]
        m1, mn = S.mean(l1[s] for s in last), S.mean(ln[s] for s in last)
        H["D4_last50_mean"] = abs(m1 - mn) <= 0.01 * abs(m1); R["last50_mean_loss"] = [m1, mn, (mn - m1) / m1]
        win = [steps[i:i + 10] for i in range(0, len(steps), 10) if len(steps[i:i + 10]) == 10]
        worst = max(abs(S.mean(ln[s] for s in w) - S.mean(l1[s] for s in w)) / abs(S.mean(l1[s] for s in w)) for w in win) if win else 1.0
        H["D5_window_3pct"] = worst <= 0.03; R["worst_10step_rel"] = worst
        H["D6_finite"] = all(math.isfinite(x) for x in list(l1.values()) + list(ln.values()))
        R["parity_steps"] = len(steps)
    else:
        for k in ("D1_rows_equal", "D2_step1_loss", "D3_step1_psum", "D4_last50_mean", "D5_window_3pct", "D6_finite"):
            H[k] = False
        R["parity_steps"] = 0
    # ---- E
    try:
        e = json.load(open(o / "E.json"))
        H["E1_sigterm_save"] = e["sigterm_rc"] == 143 and e["durable_step"] is not None and (o / "E" / "PREEMPTED.json").exists() and (o / "E" / "ckpt-latest.pt").exists()
        fs = e.get("resume_first_logged_step")
        H["E2_resume"] = e["resume_rc"] == 0 and fs is not None and e["durable_step"] is not None and e["durable_step"] < fs <= e["durable_step"] + 10
        R["preemption"] = e
    except Exception as ex:  # noqa: BLE001
        H["E1_sigterm_save"] = H["E2_resume"] = False; R["preemption"] = f"missing: {ex}"
    # ---- benches
    A, Cn = bench(o / "A"), bench(o / "C")
    sizes = {"bp768": A}
    for s in SIZES:
        if s != "bp768":
            sizes[s] = bench(o / f"B-{s}")
    gpu = (A or {}).get("gpu") or ""
    mem = next((v for k, v in GPU_MEM_GB.items() if k in gpu), None)
    b87 = sizes.get("b87")
    ratio = (b87["img_per_s"] / C3_B200_IPS) if b87 else None
    R["gpu"] = gpu; R["speed_vs_B200_from_b87"] = ratio
    tab = {}
    for s, b in sizes.items():
        if not b:
            tab[s] = None; continue
        proj = b["peak_mem_gb"] - b["data_gb"] + MIX_DATA_GB
        tab[s] = {"img_per_s_1gpu": b["img_per_s"], "params": b["params"], "ga": b["ga"], "peak_mem_gb": b["peak_mem_gb"],
                  "proj_peak_mix_gb": round(proj, 1), "fits": (gpu == "cpu") or (mem is not None and proj <= 0.92 * mem),
                  "b200_equiv_img_per_s": round(b["img_per_s"] / ratio, 1) if ratio else None,
                  "vs_c3_speed": round(b["img_per_s"] / b87["img_per_s"], 3) if b87 else None}
    R["sizes"] = tab
    H["M1_bp768_fits"] = bool(tab.get("bp768") and tab["bp768"]["fits"])
    # throughput from the 300-step parity legs (longer than the 15-step benches; preferred for the scaling number). STEP lines: img/s=
    import re
    def leg_ips(log):
        try:
            v = [float(x) for x in re.findall(r"^STEP \d+/\d+ .*?img/s=([0-9.]+)", open(log).read(), re.M)]
        except Exception:  # noqa: BLE001
            return None
        v = v[len(v) // 3:]                                   # drop compile / warm-up thirds
        return S.median(v) if v else None
    i1, iN = leg_ips(o / "D-ws1.log"), leg_ips(o / f"D-ws{n}.log")
    R["parity_leg_img_per_s"] = [i1, iN]
    R["scaling_efficiency_parity_legs"] = (iN / (n * i1)) if (i1 and iN) else None
    if A and Cn:
        R["ngpu_img_per_s"] = Cn["img_per_s"]; R["scaling_efficiency"] = Cn["img_per_s"] / (n * A["img_per_s"]); R["ngpu_world"] = Cn["world"]
        R["ngpu_peak_mem_gb"] = Cn["peak_mem_gb"]
    else:
        R["scaling_efficiency"] = None
    BM, CM = sizes.get("M"), bench(o / "C-M")
    if BM and CM:
        R["M_ngpu_img_per_s"] = CM["img_per_s"]; R["M_scaling_efficiency"] = CM["img_per_s"] / (n * BM["img_per_s"]); R["M_ngpu_peak_mem_gb"] = CM["peak_mem_gb"]
    try:
        R["sampling_bp768"] = json.load(open(o / "B-sample.json"))
    except Exception:  # noqa: BLE001
        R["sampling_bp768"] = None
    V["all_hard_pass"] = all(H.values())
    (o / "verdict.json").write_text(json.dumps(V, indent=1, default=str))
    for k, v in H.items():
        print(f"PARITY_CHECK {'PASS' if v else 'FAIL'} {k}")
    print("PARITY_REPORTED " + json.dumps(R, default=str)[:3000])
    print("PARITY_VERDICT " + ("ALL_HARD_PASS" if V["all_hard_pass"] else "HARD_FAIL"))
    return 0 if V["all_hard_pass"] else 1


if __name__ == "__main__":
    sys.exit(main())
