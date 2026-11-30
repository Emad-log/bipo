#!/usr/bin/env python3
"""Birds demo fine-tune (2026-10-11): 109M COCO main-run final EMA -> CUB-200-2011 (Reed 2016 captions), same byte layout
(caption 128 B + SEP + 8x8 thumbnail + 64x64 raster), pure raw bytes. Pilot code path = train_t2i_coco.Trainer (imported, not edited):
same data pipeline (random 64 crop of the 72 store + guarded h-flip, random caption of the image, 12% caption dropout), same loss/weights.
Changes: (1) weights warm start from --init (EMA of the 109M final, loaded into model AND ema), (2) a lean CUB eval replaces the COCO eval
(COCO colour/hidden-pair probes don't apply): val bits/dim on 128 val_monitor images (50 UNSEEN species), train bits/dim on 128 train
images (overfit gap), 32 test captions sampled at cfg 3 -> CLIP 32-way R@1 + shuffle + 'is a bird' rate (CLIP zero-shot over the 80 COCO
class names), EMA snapshot per eval. No stop rules. Checkpoint for the final head-to-head = the eval with the LOWEST val bits/dim
(pre-registered; val_monitor is disjoint from the test captions used for the verdict)."""
from __future__ import annotations
import json, sys, time
from pathlib import Path
import numpy as np
import os as _os
RES = int(_os.environ.get("BYTE_RES", "64"))   # 2026-10-14 image side (see t2i_core.RES)
import torch
HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent / "evaluation"), str(HERE.parent / "data")]


def _pop(flag, default):
    if flag in sys.argv:
        i = sys.argv.index(flag); v = sys.argv[i + 1]; del sys.argv[i:i + 2]; return v
    return default


INIT = _pop("--init", "")
LONG = "--long-rules" in sys.argv          # 2026-10-11 long run: copy gate + early stop at every eval, 64 eval captions
if LONG:
    sys.argv.remove("--long-rules")
EVAL_N = int(_pop("--eval-n", "32"))
import train_t2i_coco as B  # noqa: E402
from train_t2i import now_iso, atomic_json  # noqa: E402
import coco_eval as CE  # noqa: E402
from t2i_sampling import generate_ext  # noqa: E402
from t2i_core import encode_captions  # noqa: E402
from cub_metrics import COCO80, bird_rate, copy_check, copy_rates, down64  # noqa: E402
import eval_guard as EG  # noqa: E402  (2026-11-14 r2: SIGTERM -> EvalAbort, BR_EVAL_TIMEOUT_S -> sample metrics None)


class CubTrainer(B.Trainer):
    def __init__(self, a):
        super().__init__(a)
        if INIT and not a.resume:
            ck = torch.load(INIT, map_location="cpu", weights_only=False)
            st = {k: v.float() if v.is_floating_point() else v for k, v in ck["model"].items()}
            self.model.load_state_dict(st, strict=True); self.ema.load_state_dict(st, strict=True)
            atomic_json(self.out / "init.json", {"init": INIT, "init_step": ck.get("step"), "time": now_iso()})
            print(f"INIT from {INIT} (step {ck.get('step')})", flush=True)
        te = np.asarray(self.data.splits["test"])
        self.ev_test = np.sort(np.random.RandomState(7).choice(te, EVAL_N, replace=False))
        self.ev_caps = [self.data.val_caption(int(i)) for i in self.ev_test]

    @torch.no_grad()
    def long_rules(self, cl, im, res):
        """Copy gate (same thresholds as h2h_cub's HARD GATE) on this eval's samples + early stop: gate fails, or held-out bpd rose
        2 evals in a row."""
        if not hasattr(self, "_tr_e"):
            trp = self.data.train64(np.arange(len(self.data.train72))).reshape(-1, RES, RES, 3)
            self._tr_e = cl.images(trp).to(self.dev)
            self._tr_px = torch.as_tensor(down64(trp).reshape(len(trp), -1).astype(np.float32), device=self.dev)   # light copy check at 64
            te = np.asarray(self.data.splits["test"]); rs = np.sort(np.random.RandomState(0).choice(te, 256, replace=False))
            self._real_cc = copy_rates(copy_check(cl, self.data.val64(rs).reshape(-1, RES, RES, 3), self._tr_e, self._tr_px, self.dev))
            atomic_json(self.out / "copy-reference.json", {"real_test_256": self._real_cc, "time": now_iso()})
        cc = copy_rates(copy_check(cl, im, self._tr_e, self._tr_px, self.dev))
        gate = cc["clip_copy_rate"] <= self._real_cc["clip_copy_rate"] + 0.02 and cc["pixel_copy_rate"] <= 0.01
        res["copy"] = cc; res["copy_real_ref"] = self._real_cc; res["copy_gate_pass"] = bool(gate)
        b = [e["bits_per_dim"] for e in self.evals[-2:]] + [res["bits_per_dim"]]
        rose = len(b) == 3 and b[2] > b[1] > b[0]
        res["early_stop"] = {"bpd_last3": b, "bpd_rose_twice": bool(rose), "copy_gate_fail": not gate}
        if (rose or not gate) and not self.stop_reason:
            self.stop_reason = ("copy gate failed" if not gate else "held-out bpd rose 2 evals in a row") + f" at step {self.step}"
            atomic_json(self.out / "stop_rule.json", {**res["early_stop"], "reason": self.stop_reason, "time": now_iso()})
        print(f"COPY step {self.step} clip_rate {cc['clip_copy_rate']:.3f} (real {self._real_cc['clip_copy_rate']:.3f}) "
              f"pixel_rate {cc['pixel_copy_rate']:.3f} gate {'PASS' if gate else 'FAIL'} | stop {self.stop_reason}", flush=True)

    @torch.no_grad()
    def evaluate(self):
        a = self.a
        self.phase = "eval"; self.write_status(force=True); t0 = time.time()
        EG.start(EG.default_timeout(self.cuda))
        try:
            return self._evaluate_cub(a, t0)
        except EG.EvalAbort as e:   # SIGTERM: nothing written for this eval (no snapshot, no ckpt, no row); the loop exits 143
            print(f"EVAL_ABORTED step {self.step}: {e} after {time.time() - t0:.1f}s; no snapshot / checkpoint / evals row", flush=True)
            raise
        finally:
            EG.stop()
            if self.cuda:
                B.set_sdpa(a.sdpa)

    def _evaluate_cub(self, a, t0):
        if self.cuda:
            B.set_sdpa("auto")
        m = self.ema; frac = self.step / self.total_steps
        res = {"step": self.step, "frac": round(frac, 4), "images_seen": self.images_seen, "time": now_iso()}
        vm = self.data.splits["val_monitor"]
        sel = np.sort(np.random.RandomState(3).choice(vm, min(a.val_images, len(vm)), replace=False))
        res["info_val"] = CE.info_gain(m, self.data, sel, self.dev, a.eval_bs, thumb=a.thumb)
        res["bits_per_dim"] = res["info_val"]["image_bits_per_dim"]
        EG.check("after val bpd")
        # train-image bpd (same function; CocoData.val64 -> temporarily point at train72 for the train subset)
        tr = np.sort(np.random.RandomState(4).choice(self.N, min(a.val_images, self.N), replace=False))
        # 2026-11-28 (8x B300 smoke): `tr` indexes the N TRAINING rows, but data.train72 / cap_train are indexed by STORE row. On a COCO+web mix the
        # store has holes (dropped web rows: empty caption list, in no split), so a raw 0..N-1 draw hit one -> ZeroDivisionError in val_caption.
        # Map through the trainer's split rows (tr_rows; absent on CUB, where they coincide).
        _rows = getattr(self, "tr_rows", None)
        if _rows is not None:
            tr = np.sort(np.asarray(_rows)[tr])
        # 2026-11-29 (1B run, step 546,875 crash on a stale bundle): fail LOUDLY if the slice ever holds a caption-less store row again,
        # instead of scoring junk rows with a blank caption (coco64.val_caption now returns "" for an empty list).
        _cd = getattr(getattr(self, "data", None), "cap_train", None)
        if _cd is not None:
            _bad = [int(r) for r in tr if not _cd[int(r)]]
            if _bad:
                raise RuntimeError(f"TRAIN_SLICE_BAD step {getattr(self, 'step', '?')}: {len(_bad)} of {len(tr)} train-bpd rows have no caption "
                                   f"(first {_bad[:5]}); tr_rows mapping missing or store changed")
        v72, cv = self.data.val72, self.data.cap_val
        self.data.val72, self.data.cap_val = self.data.train72, self.data.cap_train
        try:
            res["info_train"] = CE.info_gain(m, self.data, tr, self.dev, a.eval_bs, thumb=a.thumb)
        finally:
            self.data.val72, self.data.cap_val = v72, cv
        res["train_bits_per_dim"] = res["info_train"]["image_bits_per_dim"]
        res["overfit_gap_bpd"] = res["bits_per_dim"] - res["train_bits_per_dim"]
        EG.check("after train bpd")
        ts = time.time()
        try:
            im, th = generate_ext(m, self.ev_caps, a.cfg, self.dev, 1234, a.thumb, rows=EG.rows(self.cuda))
            res["sample_seconds"] = round(time.time() - ts, 1)
            EG.check("after sampling")
            cl = self.clip()
            res["caption"] = CE.caption_scores(cl, im, self.ev_caps)
            res["bird_rate"] = bird_rate(cl, im)
            if LONG:
                self.long_rules(cl, im, res)
            np.savez_compressed(self.out / "grids" / f"eval-step{self.step:07d}.npz", images=im, captions=np.array(self.ev_caps))
        except EG.EvalTimeout as e:   # bpd is kept; no samples -> sample metrics None, copy gate not passed (cannot be checked)
            res["eval_timeout"] = {"where": str(e), "seconds": round(time.time() - t0, 1)}
            res["caption"] = {"r1": None, "shuffle_r1": None, "timeout": True}; res["bird_rate"] = {"rate": None, "timeout": True}
            if LONG:
                res["copy_gate_pass"] = False
            print(f"EVAL_TIMEOUT step {self.step}: {e}; bits/dim kept, sample metrics None", flush=True)
        EG.check("before save")
        if self.cuda:
            B.set_sdpa(a.sdpa)
        snap = {"schema_version": 3, "model": {k: v.to(torch.bfloat16) if v.is_floating_point() else v for k, v in m.state_dict().items()},
                "settings_t2i": vars(a), "step": self.step, "ema": True, "data_manifest": self.data.manifest.get("sha256")}
        B.atomic_save(snap, self.out / f"ema-step{self.step:07d}.pt")
        self.save()
        res["eval_seconds"] = round(time.time() - t0, 1)
        self.evals.append(res)
        with (self.out / "evals.jsonl").open("a") as fh:
            fh.write(json.dumps(res) + "\n")
        f3 = lambda x: "na" if x is None else f"{x:.3f}"
        print(f"CUBEVAL step {self.step} val_bpd {res['bits_per_dim']:.4f} train_bpd {res['train_bits_per_dim']:.4f} "
              f"gap {res['overfit_gap_bpd']:.4f} r1 {f3(res['caption']['r1'])} shuffle {f3(res['caption']['shuffle_r1'])} "
              f"bird {f3(res['bird_rate']['rate'])} ({res['eval_seconds']}s)", flush=True)
        self.phase = "train"; self.write_status(force=True)
        if self.cuda:
            torch.cuda.empty_cache()
        return res


def main():
    a = B.parse()
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    if a.bench:
        tr = CubTrainer(a); tr.bench(a.bench); return 0
    tr = CubTrainer(a)
    if "--eval-only-smoke" in sys.argv:
        pass
    tr.run()
    ok = [e for e in tr.evals if e.get("copy_gate_pass", True)]
    pool = ok or tr.evals
    best = min(pool, key=lambda e: e["bits_per_dim"])
    atomic_json(out / "best.json", {"step": best["step"], "bits_per_dim": best["bits_per_dim"], "ckpt": str(out / f"ema-step{best['step']:07d}.pt"),
                                    "rule": "lowest val_monitor bits/dim among evals that passed the copy gate (pre-registered)",
                                    "no_eval_passed_gate": not ok, "stop_reason": tr.stop_reason, "time": now_iso()})
    print("BEST", best["step"], best["bits_per_dim"], flush=True)
    (out / "exit.txt").write_text("0\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
