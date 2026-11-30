#!/usr/bin/env python3
"""Re-projection of the rest of a run from MEASURED throughput (2026-11-24, review). Report only: never stops anything.
  reproj.py bench --cost RUN/cost.txt --images N --gpus G --rate R --spent S --tail-h H [--proj-max P] [--plan-img-s X] --out REPROJ.json
  reproj.py live  --train-log RUN/train.log [--window K] --images N --gpus G --rate R --spent S --tail-h H [...] --out REPROJ-live.json
bench: img/s = the BENCH median in cost.txt (bigrun_cost.py). live: median img/s of the last K trainer "STEP s/T ... img/s=X" lines and
the images still to train = (T - s) / T x N. Projected spend = spent + (train left + tail) x G x R. Tail = evals + final samples +
scoring + mirror at the same rate (make_env's 1.65 h for the 1B sizes). With --proj-max the verdict says whether the in-VM projection
cap still holds, and how many images WOULD fit it at the measured speed."""
import argparse, json, re, statistics, sys, time


def measure_bench(path):
    t = open(path).read()
    m = re.search(r"BENCH n=\d+ img/s \[[^\]]*\] median ([0-9.]+)", t)
    if not m:
        raise SystemExit("no BENCH median in " + path)
    return float(m.group(1)), None, None


def measure_live(path, window):
    rows = []
    for l in open(path, errors="replace"):
        m = re.match(r"STEP (\d+)/(\d+) .*img/s=([0-9.]+)", l)
        if m:
            rows.append((int(m.group(1)), int(m.group(2)), float(m.group(3))))
    if len(rows) < 3:
        raise SystemExit(f"only {len(rows)} STEP lines with img/s in {path}: too early to re-project")
    w = rows[-window:]
    return statistics.median(r[2] for r in w), w[-1][0], w[-1][1]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["bench", "live"]); ap.add_argument("--cost"); ap.add_argument("--train-log"); ap.add_argument("--window", type=int, default=30)
    ap.add_argument("--images", type=float, required=True); ap.add_argument("--gpus", type=int, required=True); ap.add_argument("--rate", type=float, required=True)
    ap.add_argument("--spent", type=float, default=0.0); ap.add_argument("--tail-h", type=float, default=1.65)
    ap.add_argument("--proj-max", type=float); ap.add_argument("--plan-img-s", type=float); ap.add_argument("--out", required=True)
    a = ap.parse_args()
    if a.mode == "bench":
        ips, step, total = measure_bench(a.cost); left = a.images
    else:
        ips, step, total = measure_live(a.train_log, a.window); left = max(0.0, (total - step) / total * a.images)
    if ips <= 0:
        raise SystemExit("img/s <= 0")
    per_h = a.gpus * a.rate
    train_h = left / ips / 3600
    proj = a.spent + (train_h + a.tail_h) * per_h
    out = {"mode": a.mode, "time": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "img_per_s": round(ips, 1),
           "plan_img_per_s": a.plan_img_s, "vs_plan": round(ips / a.plan_img_s, 3) if a.plan_img_s else None,
           "images_left": int(left), "train_h_left": round(train_h, 2), "tail_h": a.tail_h, "rate_per_gpu_h": a.rate, "gpus": a.gpus,
           "spent_usd": round(a.spent, 2), "projected_total_usd": round(proj, 1), "step": step, "total_steps": total}
    if a.proj_max is not None:
        room = a.proj_max - a.spent - a.tail_h * per_h
        out.update(proj_max_usd=a.proj_max, ok=bool(proj <= a.proj_max),
                   images_that_fit=int(max(0.0, room) / per_h * 3600 * ips) if per_h > 0 else None)
    json.dump(out, open(a.out, "w"), indent=1)
    v = "" if a.proj_max is None else (" OK" if out["ok"] else " OVER the in-VM projection cap (the trainer's spend cap will stop cleanly; the outer cap binds)")
    print(f"{a.mode}: {ips:.0f} img/s" + (f" ({out['vs_plan']:.2f}x plan)" if a.plan_img_s else "") +
          f", {left / 1e6:.1f}M images left = {train_h:.1f} h train + {a.tail_h} h tail -> ${proj:.0f} total at ${a.rate}/GPU-h x {a.gpus}{v}")


if __name__ == "__main__":
    sys.exit(main())
