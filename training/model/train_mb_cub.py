#!/usr/bin/env python3
"""MegaByte vs flat test (2026-10-12). Thin wrapper around train_t2i_cub.CubTrainer (not edited): same data pipeline, loss, weights,
evals (val bpd, train bpd, CLIP R@1 + shuffle, bird rate, copy gate, grids, EMA snapshots), FROM SCRATCH (no --init).
--arch flat      -> the usual GPTByte (make_model_l)
--arch megabyte  -> megabyte.MegaByte with --mb-* sizes; sampling dispatches to megabyte.sample_mb.
--arch hybblk    -> 2026-11-24 D: hybrid_block.HybridBlock (--mb-patch 48, tiny local); sampling dispatches to hybrid_block.sample_blk.
--minutes M     -> fixed WALL-CLOCK training budget: total steps = M*60*img_s/batch, img_s measured by a short bench in this process
                    (bench steps are discarded: the model + optimizer + EMA are rebuilt after the bench)."""
from __future__ import annotations
import sys, json, time, math
from pathlib import Path
HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent / "evaluation"), str(HERE.parent / "data")]


def _pop(flag, default, typ=str):
    if flag in sys.argv:
        i = sys.argv.index(flag); v = sys.argv[i + 1]; del sys.argv[i:i + 2]; return typ(v)
    return default


ARCH = _pop("--arch", "flat")
MB = dict(d_global=_pop("--mb-dg", 768, int), n_global=_pop("--mb-ng", 5, int), h_global=_pop("--mb-hg", 12, int),
          d_local=_pop("--mb-dl", 256, int), n_local=_pop("--mb-nl", 4, int), h_local=_pop("--mb-hl", 4, int), patch=_pop("--mb-patch", 12, int))
MINUTES = _pop("--minutes", 0.0, float)
import torch  # noqa: E402
import t2i_core  # noqa: E402
import t2i_sampling as TS  # noqa: E402
import megabyte as MBm  # noqa: E402
import hybrid_byte as HBm  # noqa: E402  (2026-10-13: --arch hybrid = flat front + MegaByte image)
import hybrid_block as HKm  # noqa: E402  (2026-11-24 D: --arch hybblk = flat 322-byte front + 256 patches of 48 bytes, --mb-patch 48)
import train_t2i_coco as B  # noqa: E402

# 2026-11-24 D: every arch whose shape is the --mb-* dict (saved as settings_t2i["mb"]; mb_final.load rebuilds the model from it).
# train_p4x.main and train_hn.main read this tuple: an arch missing here would save mb=None and its EMA snapshot could not be loaded.
MB_ARCHS = ("megabyte", "hybrid", "hybrid128", "hybblk")
_flat_make = B.make_model_l
_flat_sample = TS.sample_ext


def make_model_any(d_model, n_layers, n_heads, pos="learned", layout=None):
    if ARCH == "megabyte":
        return MBm.MegaByte(layout.seq, **MB)
    if ARCH == "hybrid":
        return HBm.HybridByte(layout.seq, **MB)
    if ARCH == "hybblk":
        return HKm.HybridBlock(layout.seq, **MB)
    if ARCH == "hybrid128":
        import hybrid128 as H128
        return H128.Hybrid128(layout.seq, **MB)
    return _flat_make(d_model, n_layers, n_heads, pos, layout)


def sample_any(model, prefixes, layout, cfg_w=1.0, thumb=TS.PLAIN, img=TS.PLAIN, generator=None, n=t2i_core.IMG_BYTES):
    if getattr(model, "arch", "flat") not in MB_ARCHS:
        return _flat_sample(model, prefixes, layout, cfg_w, thumb, img, generator, n)
    model.eval(); dev = prefixes.device; Bn = prefixes.shape[0]
    rows = torch.cat([prefixes, t2i_core.encode_captions([""], dev)[0][0].view(1, -1).expand(Bn, -1)]) if cfg_w != 1.0 else prefixes
    pick = lambda lg, kind: torch.multinomial(TS.probs(lg, **{k: (thumb if kind == "thumb" else img)[k] for k in ("t", "k", "p")}), 1, generator=generator)  # noqa: E731
    if model.arch == "hybrid128":
        import hybrid128 as H128
        return H128.sample_h128(model, rows, Bn, cfg_w, pick, n, layout.thumb_bytes)
    if model.arch == "hybblk":   # 2026-11-24 D: KV-cached global + local; the image comes back in RASTER order (same contract as sample_hb)
        return HKm.sample_blk(model, rows, layout, Bn, cfg_w, pick, n)
    return (HBm.sample_hb if model.arch == "hybrid" else MBm.sample_mb)(model, rows, layout, Bn, cfg_w, pick, n)


B.make_model_l = make_model_any
TS.sample_ext = sample_any
sys.argv += []
import train_t2i_cub as C  # noqa: E402


def main():
    a = B.parse()
    a.arch = ARCH; a.mb = MB if ARCH in MB_ARCHS else None
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    if MINUTES:
        if (out / "budget.json").exists():
            bj = json.loads((out / "budget.json").read_text())
        else:
            a2 = B.parse(); a2.images = a.batch * 1000; a2.out = str(out / "bench"); a2.evals = 1
            t = C.CubTrainer(a2); r = t.bench(30)
            del t; torch.cuda.empty_cache()
            steps = int(MINUTES * 60 * r["img_per_s"] / a.batch)
            bj = {"minutes": MINUTES, "bench": r, "steps": steps, "images": steps * a.batch, "arch": ARCH, "mb": a.mb}
            (out / "budget.json").write_text(json.dumps(bj, indent=1))
        a.images = bj["images"]
        print("BUDGET " + json.dumps(bj), flush=True)
    tr = C.CubTrainer(a)
    print(f"ARCH {ARCH} params {tr.n_params} seq {tr.layout.seq}", flush=True)
    t0 = time.time(); tr.run()
    ok = [e for e in tr.evals if e.get("copy_gate_pass", True)]
    pool = ok or tr.evals
    best = min(pool, key=lambda e: e["bits_per_dim"])
    C.atomic_json(out / "best.json", {"step": best["step"], "bits_per_dim": best["bits_per_dim"], "ckpt": str(out / f"ema-step{best['step']:07d}.pt"),
                                      "arch": ARCH, "params": tr.n_params, "train_seconds": round(time.time() - t0, 1),
                                      "rule": "lowest val_monitor bits/dim among evals that passed the copy gate (pre-registered)",
                                      "no_eval_passed_gate": not ok, "stop_reason": tr.stop_reason, "time": C.now_iso()})
    print("BEST", best["step"], best["bits_per_dim"], flush=True)
    (out / "exit.txt").write_text("0\n")


if __name__ == "__main__":
    main()
