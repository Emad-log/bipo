#!/usr/bin/env python3
"""Cost / wall-time projection from bench.json files.
  python bigrun/bigrun_cost.py RUN/bench-1.json RUN/bench-2.json RUN/bench-3.json --rate 2.0 --images 20000000
  python bigrun/bigrun_cost.py --img-s 30 --rate 2.0          (no bench yet: plug in an assumed img/s)
usd_per_M = rate / (img_s * 3600) * 1e6, times --overhead (evals, ckpt saves, sampling; the COCO B bench measured ~1.05x
(80.8 bench img/s vs 76.9 incl. eval); older runs needed 1.43x). --slow = host variance (we saw 1.6-1.7x between H100 hosts).
Uses the MEDIAN bench img/s. Prints a table; never rents anything.
2026-11-10: --gpus N = the bench ran with DDP on N GPUs (BR_NGPU): img/s is then the whole job's, and every $ uses rate x N. A bench.json
with world_size overrides --gpus (a 1-GPU bench is never priced as 8 GPUs or the reverse)."""
import argparse, json, statistics


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("bench", nargs="*"); ap.add_argument("--img-s", type=float); ap.add_argument("--rate", type=float, default=2.0)
    ap.add_argument("--images", type=float, default=20e6); ap.add_argument("--overhead", type=float, default=1.10)
    ap.add_argument("--slow", type=float, default=1.7); ap.add_argument("--gpus", type=int, default=1)
    a = ap.parse_args()
    B = [json.load(open(p)) for p in a.bench]
    if B:
        ws = {int(b.get("world_size") or 1) for b in B}
        if len(ws) > 1:
            raise SystemExit(f"bench files mix world sizes {sorted(ws)}")
        w = ws.pop()
        if w != a.gpus:
            print(f"WARN bench ran on {w} GPU(s) but --gpus {a.gpus}: pricing what was MEASURED ({w} GPU). Scaling is not assumed; "
                  f"delete bench-*.json and re-bench with BR_NGPU={a.gpus} for a {a.gpus}-GPU number")
            a.gpus = w
        ips = statistics.median(b["img_per_s"] for b in B)
        print(f"BENCH n={len(B)} img/s {[b['img_per_s'] for b in B]} median {ips:.2f} params {B[0].get('params')} "
              f"peak_mem_gb {max((b.get('peak_mem_gb') or 0) for b in B)} data_gb {B[0].get('data_gb')} gpu {B[0].get('gpu')} ga {B[0].get('grad_accum')}")
    elif a.img_s:
        ips = a.img_s; print(f"ASSUMED img/s {ips} (not measured)")
    else:
        raise SystemExit("give bench.json files or --img-s")
    per_m = a.rate * a.gpus / (ips * 3600) * 1e6 * a.overhead
    print(f"USD_PER_M_IMAGES {per_m:.2f} at ${a.rate}/GPU-h x {a.gpus} GPU, overhead {a.overhead}x (slow host x{a.slow}: {per_m * a.slow:.2f})")
    print(f"images      hours({a.gpus} GPU)  days   USD      USD slow-host")
    for n in sorted({10e6, 20e6, 50e6, a.images}):
        h = n / ips / 3600 * a.overhead
        print(f"{n / 1e6:6.1f}M  {h:12.1f}  {h / 24:5.1f}  {per_m * n / 1e6:7.0f}  {per_m * n / 1e6 * a.slow:7.0f}")
    if a.gpus > 1:
        print(f"NOTE {a.gpus} GPUs with DDP (one run, global batch unchanged). img/s and $ are for the whole {a.gpus}-GPU job.")
    print(f"PROJECTION images={a.images / 1e6:.1f}M usd={per_m * a.images / 1e6:.0f} hours={a.images / ips / 3600 * a.overhead:.1f}")


if __name__ == "__main__":
    main()
