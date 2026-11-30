#!/usr/bin/env python3
"""p4x pilot trainer (2026-10-20). Thin wrapper on train_mb_cub / train_t2i_cub.CubTrainer (same data pipeline, loss, weights, CUB-style
evals, bf16 EMA snapshots, best.json rule as hb / p1f). Additions only:
  --halt-images N   stop right after the first eval at >= N images (pilot: the schedule is defined over the FULL --images, so the LR
                    curve to the pilot point is exactly the full run's; plan section 1 "schedule defined over 5,018,240, stopped after its
                    first eval")
  --save-every N    ckpt-latest.pt (model + EMA + AdamW + RNG + data position) every N steps (resume with --resume OUT/ckpt-latest.pt)
  --k4-warmup W     K4 stability monitor (p4x_rules.BlowupMonitor) on the train img_bpd at every log step after W steps; on a trip it
                    writes OUT/K4.json and stops (no best.json -> the pipeline sees the K4 file). Non-finite loss: the trainer raises.
  --save-every-min M  2026-11-14: ALSO save every M minutes of wall clock (whichever of the two comes first). Saves are async
                    (model/ckpt_async.py): a host snapshot at the step boundary, written by a background thread; on SIGTERM no new
                    save starts, an in-flight one gets BR_TERM_FLUSH_S (30 s) to land, then exit 143.
  --ckpt-local DIR  2026-11-14: write each save to DIR (fast local disk) first, then copy it to OUT/ckpt-latest.pt. Resume picks the
                    newest complete checkpoint among --resume and DIR/ckpt-step*.pt.
  --bench N         bench N steps; bench.json gets peak_mem_gb (incl. the data store on GPU) and data_gb (that store) for rule K1
Prints MEM lines (peak GPU GB) at the first log step and after every eval.
Resume safety (review 2026-10-20 fix 5): ckpt-latest also stores p4x_stop_reason; on --resume, an arm that already reached its halt
point (ckpt images_seen >= --halt-images, or a stored stop_reason / OUT/halt.json) is NOT retrained: its evals are re-read from
OUT/evals.jsonl (the eval's ckpt-latest is written before evals.append), the halt eval is re-run once only if it is missing, and
best.json is written. An OUT/K4.json from an earlier attempt -> exit 4 at once (no training).
All other flags = train_mb_cub (e.g. --arch hybrid --mb-dg 1536 ... --init WARM.pt; 2026-11-24 D: --arch hybblk --mb-patch 48)."""
from __future__ import annotations
import json, math, os, sys, time
from pathlib import Path


def _pop(flag, default, typ=str):
    if flag in sys.argv:
        i = sys.argv.index(flag); v = sys.argv[i + 1]; del sys.argv[i:i + 2]; return typ(v)
    return default


HALT = _pop("--halt-images", 0, int)
SAVE_EVERY = _pop("--save-every", 0, int)
K4_WARMUP = _pop("--k4-warmup", -1, int)
BENCH = _pop("--bench", 0, int)
SAVE_MIN = _pop("--save-every-min", 0.0, float)   # 2026-11-14: time-based periodic save (0 = off)
CKPT_LOCAL = _pop("--ckpt-local", "", str)         # 2026-11-14: fast local dir for async saves ("" = write OUT/ckpt-latest.pt directly)
TERM_FLUSH_S = float(os.environ.get("BR_TERM_FLUSH_S", "30"))
STOP_AFTER = _pop("--stop-after-steps", 0, int)   # GPU smoke only: simulated host death right after step N's ckpt-latest save (exit 75)
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import torch  # noqa: E402
import train_mb_cub as W  # noqa: E402  (pops --arch/--mb-*; train_t2i_cub pops --init/--eval-n/--long-rules)
import p4x_rules as R  # noqa: E402
import ckpt_async as CA  # noqa: E402
import ddp_util as DD  # noqa: E402
import atexit  # noqa: E402
C, B = W.C, W.B


class P4xTrainer(C.CubTrainer):
    def __init__(self, a):
        self._loaded_stop = None; self.need_halt_eval = False
        self.ackpt = None; self._resumed_from = None
        super().__init__(a)
        if self.is_main():
            self.ackpt = CA.AsyncCkpt(self.out, Path(CKPT_LOCAL) if CKPT_LOCAL else None, log=lambda m: print(m, flush=True))
            if self._resumed_from is not None:
                self.ackpt.durable_step = self._resumed_from[0] if self._resumed_from[1].resolve() == (self.out / "ckpt-latest.pt").resolve() else None
            atexit.register(self._ckpt_atexit)
        if SAVE_MIN or CKPT_LOCAL:
            print(f"CKPT_MODE async save_every {SAVE_EVERY} steps / {SAVE_MIN} min, local {CKPT_LOCAL or '-'}, term_flush {TERM_FLUSH_S}s", flush=True)
        self.k4 = R.BlowupMonitor(K4_WARMUP) if K4_WARMUP >= 0 else None
        self._k4_acc = None; self._k4_n = 0; self._mem_said = False
        self.data_gb = 0.0 if self.train_imgs is None else self.train_imgs.numel() * self.train_imgs.element_size() / 1e9   # 2026-11-24: host store -> 0 on the GPU
        if a.resume:
            print(f"RESUMED from step {self.step} images {self.images_seen} evals {len(self.evals)}", flush=True)
            if self.is_main():
                self._trim_future_evals()
            self._resume_halt_check()
            self._resume_eval_check()

    # ---- resume safety: never retrain an arm that already reached its halt point
    def save(self, mode="queue"):
        """2026-11-14: async (see ckpt_async.py). mode: async = skip if a save is still writing (periodic saves), queue = wait for that
        one, then write in the background (eval saves), block = write and wait (spend cap, simulated death)."""
        if not self.is_main():   # 2026-11-10 DDP: rank 0 writes the (unwrapped, single-GPU-compatible) checkpoint
            return
        ck = {"schema_version": 3, "model": self.model.state_dict(), "ema": self.ema.state_dict(), "optimizer": self.opt.state_dict(),
              "step": self.step, "images_seen": self.images_seen, "settings_t2i": vars(self.a), "evals": self.evals,
              "np_rng": self.np_rng.bit_generator.state, "perm": self.perm, "perm_pos": self.perm_pos,
              "cpu_rng": torch.get_rng_state(), "cuda_rng": self._cuda_rng(),
              "p4x_stop_reason": self.stop_reason, "data_n": getattr(self, "N", None), "p4x_halt_images": HALT, "world_size": self.dist.world}
        if self.ackpt is None:   # only during __init__ (never in practice)
            CA.atomic_torch_save(ck, self.out / "ckpt-latest.pt"); return
        return self.ackpt.submit(ck, self.step, mode)

    def _ckpt_atexit(self):   # normal exit: let the last save land (the writer thread is a daemon); preemption sets the budget
        if self.ackpt is not None and self.ackpt.busy():
            print(f"CKPT_WAIT_EXIT step {self.ackpt.inflight_step}", flush=True)
            self.ackpt.wait(getattr(self, "_exit_budget", None))

    def ckpt_flush(self):
        if self.ackpt is not None:
            self.ackpt.wait()

    def preempt_exit(self):
        """2026-11-14: SIGTERM agreed on all ranks. No new save (a b300 save takes ~80 s on a network SSD, more than the 60 s spot
        gives). Rank 0 waits up to BR_TERM_FLUSH_S for an in-flight save, records what is durable, all ranks exit 143."""
        t0 = time.time()
        if self.is_main():
            done = self.ackpt.wait(TERM_FLUSH_S) if self.ackpt else True
            self._exit_budget = 0.0
            dur = self.ackpt.durable_step if self.ackpt else None
            C.atomic_json(self.out / "PREEMPTED.json", {"step": self.step, "images_seen": self.images_seen, "signal": DD.TERM.signum,
                                                        "world": self.dist.world, "time": C.now_iso(), "durable_ckpt_step": dur,
                                                        "inflight_landed": done, "inflight_step": None if done else self.ackpt.inflight_step,
                                                        "steps_since_durable": None if dur is None else self.step - dur,
                                                        "flush_seconds": round(time.time() - t0, 1)})
            (self.out / "exit.txt").write_text("143\n")
            print(f"PREEMPT_EXIT step {self.step}: no new save; in-flight {'landed' if done else 'ABANDONED (previous ckpt kept)'}; "
                  f"durable ckpt step {dur} ({time.time() - t0:.1f}s), exit 143", flush=True)
        self.dist.finish()
        sys.stdout.flush(); sys.stderr.flush()
        if self.ackpt is not None and self.ackpt.busy():
            # the writer thread is still inside torch.save / the copy: a normal interpreter shutdown under it can segfault (seen on
            # CPU, rc -11). Its .tmp file is never used; leave at once with the preemption code.
            os._exit(143)
        raise SystemExit(143)

    def load(self, path):
        cs = CA.candidates(Path(path), Path(CKPT_LOCAL) if CKPT_LOCAL else None)   # 2026-11-14: newest complete checkpoint
        if not cs:
            raise FileNotFoundError(f"--resume: no complete checkpoint at {path} or in {CKPT_LOCAL or '(no --ckpt-local)'}")
        path = cs[0][1]; self._resumed_from = (cs[0][0], Path(path))
        print(f"RESUME_PICK {path} step {cs[0][0]} (candidates: {[(s, str(p)) for s, p in cs]})", flush=True)
        super().load(path)
        try:   # second read only of a tiny key would need the whole file; peek via mmap (no extra RAM for tensors)
            ck = torch.load(path, map_location="cpu", weights_only=False, mmap=True)
            self._loaded_stop = ck.get("p4x_stop_reason"); del ck
        except Exception:
            self._loaded_stop = None

    def _trim_future_evals(self):
        """2026-11-14: saves are async, so an eval row can be on disk while the checkpoint for that step never landed (preempted
        mid-write). Rows past the resumed step come from lost work and will be re-made: drop them so no step appears twice."""
        for f in ("evals.jsonl", "evals-extra.jsonl"):
            fp = self.out / f
            if not fp.exists():
                continue
            rows = [l for l in fp.read_text().splitlines() if l.strip()]
            keep = [l for l in rows if json.loads(l).get("step", 0) <= self.step]
            if len(keep) != len(rows):
                tmp = fp.with_suffix(".jsonl.tmp"); tmp.write_text("".join(l + "\n" for l in keep)); os.replace(tmp, fp)
                print(f"EVALS_TRIM {f}: dropped {len(rows) - len(keep)} row(s) past resumed step {self.step}", flush=True)

    def _resume_eval_check(self):
        """2026-11-14 r2: resumed exactly AT an eval step (a periodic save landed at that step, then the eval was aborted by SIGTERM
        or the VM died): the loop would step past it, so that eval runs first, inside the loop (run() -> need_step_eval). If its row
        is in evals.jsonl (written after the checkpoint was snapshotted) it is adopted instead of re-run. DDP: every rank decides
        the same (same step, same eval_steps); only rank 0 reads/evaluates."""
        self.need_step_eval = False
        if self.need_halt_eval or self.stop_reason or self.step not in self.eval_steps:
            return
        if any(e.get("step") == self.step for e in self.evals):
            return
        ej = self.out / "evals.jsonl"
        rows = [json.loads(l) for l in ej.read_text().splitlines() if l.strip()] if (self.is_main() and ej.exists()) else []
        got = [r for r in rows if r.get("step") == self.step]
        if got and (self.out / f"ema-step{self.step:07d}.pt").exists():
            self.evals.append(got[-1]); print(f"RESUME_EVAL_ADOPT step {self.step}: eval row from evals.jsonl", flush=True); return
        if got:   # row without its snapshot: drop it, the eval is re-run
            keep = [r for r in rows if r.get("step") != self.step]
            tmp = ej.with_suffix(".jsonl.tmp"); tmp.write_text("".join(json.dumps(r) + "\n" for r in keep)); os.replace(tmp, ej)
        self.need_step_eval = True
        print(f"RESUME_STEP_EVAL step {self.step} is an eval step with no eval on record: running it before training", flush=True)

    def _resume_halt_check(self):
        halt_file = self.out / "halt.json"
        hj = json.loads(halt_file.read_text()) if halt_file.exists() else None
        reached = bool(HALT) and (self.images_seen >= HALT or (hj is not None and hj.get("step") == self.step))
        if self._loaded_stop and not reached:
            self.stop_reason = self._loaded_stop
            print(f"RESUME_STOPPED stored stop_reason: {self.stop_reason}", flush=True); return
        if not reached:
            return
        ev = {}
        ej = self.out / "evals.jsonl"
        if ej.exists():
            for l in ej.read_text().splitlines():
                if l.strip():
                    e = json.loads(l); ev[e["step"]] = e
        for e in self.evals:
            ev.setdefault(e["step"], e)
        self.evals = [ev[k] for k in sorted(ev)]
        if self.step in ev:
            self.stop_reason = self._loaded_stop or f"pilot halt at {self.images_seen} images (>= {HALT})"
            if hj is None:
                C.atomic_json(halt_file, {"step": self.step, "images_seen": self.images_seen, "halt_images": HALT,
                                          "bits_per_dim": ev[self.step]["bits_per_dim"], "time": C.now_iso(), "restored_on_resume": True})
            print(f"RESUME_HALTED arm already at its halt point (step {self.step}, images {self.images_seen}): not retraining", flush=True)
        else:
            self.need_halt_eval = True      # died between the eval's ckpt save and its evals.jsonl write: re-run that one eval
            print(f"RESUME_HALT_EVAL step {self.step} >= halt but its eval row is missing: re-running the halt eval only", flush=True)

    def _mem(self, where):
        if self.cuda:
            print(f"MEM {where} step {self.step} peak_gb {torch.cuda.max_memory_allocated() / 1e9:.2f} data_gb {self.data_gb:.2f}", flush=True)

    def train_step(self):
        tot = super().train_step()
        if self.k4 is not None:
            self._k4_acc = tot.detach() if self._k4_acc is None else self._k4_acc + tot.detach(); self._k4_n += 1
            if self.step % self.a.log_every == 0:
                bpd = float(self._k4_acc[1]) / self._k4_n / math.log(2); self._k4_acc = None; self._k4_n = 0
                why = self.k4.update(self.step, bpd)
                if why and not self.stop_reason:
                    self.stop_reason = why
                    C.atomic_json(self.out / "K4.json", {"reason": why, "step": self.step, "img_bpd": bpd, "running_min": self.k4.min,
                                                         "time": C.now_iso()})
                    print("K4_TRIP " + why, flush=True)
        if not self._mem_said and self.step >= self.a.log_every:
            self._mem("first-log"); self._mem_said = True
        due = SAVE_EVERY and self.step % SAVE_EVERY == 0
        if SAVE_MIN and self.ackpt is not None and time.time() - self.ackpt.last_submit_t >= SAVE_MIN * 60:
            due = True
        if due and self.step < self.total_steps and self.is_main():
            t0 = time.time(); ok = self.save("async")
            if ok is not False:
                print(f"CKPT step {self.step} images {self.images_seen} ckpt-latest queued (snapshot {time.time() - t0:.1f}s, async write)", flush=True)
        if STOP_AFTER and self.step == STOP_AFTER:
            if self.ackpt is not None and self.ackpt.inflight_step == self.step:
                self.ackpt.wait()
            else:
                self.save("block")
            self.dist.barrier()   # DDP: nobody exits before rank 0's save is on disk
            print(f"SIMULATED_DEATH after step {self.step} (ckpt-latest saved, no best.json)", flush=True)
            sys.stdout.flush(); os._exit(75)
        return tot

    def evaluate(self):
        res = super().evaluate()
        self._mem("eval")
        if HALT and self.images_seen >= HALT and not self.stop_reason:
            self.stop_reason = f"pilot halt at {self.images_seen} images (>= {HALT})"
            C.atomic_json(self.out / "halt.json", {"step": self.step, "images_seen": self.images_seen, "halt_images": HALT,
                                                   "bits_per_dim": res["bits_per_dim"], "time": C.now_iso()})
            print("HALT " + self.stop_reason, flush=True)
        return res

    def bench(self, n):
        r = super().bench(n)
        r["data_gb"] = round(self.data_gb, 3)
        C.atomic_json(self.out / "bench.json", r)
        print("BENCH_P4X " + json.dumps(r), flush=True)
        return r


def main():
    a = B.parse()
    a.arch = W.ARCH; a.mb = W.MB if W.ARCH in W.MB_ARCHS else None   # 2026-11-24 D: MB_ARCHS includes hybblk
    a.p4x = {"halt_images": HALT, "save_every": SAVE_EVERY, "k4_warmup": K4_WARMUP}
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    if (out / "K4.json").exists() and not BENCH:
        print(f"K4 stop (earlier attempt): {(out / 'K4.json').read_text().strip()[:300]}", flush=True); (out / "exit.txt").write_text("4\n"); return 4
    tr = P4xTrainer(a)
    print(f"ARCH {W.ARCH} params {tr.n_params} seq {tr.layout.seq} mb {json.dumps(a.mb)} grad_accum {a.grad_accum} lr {a.lr}", flush=True)
    if BENCH:
        tr.bench(BENCH); return 0
    t0 = time.time()
    if tr.need_halt_eval:
        tr.evaluate()
    if not tr.stop_reason:
        tr.run()
    else:
        print("STOPPED " + tr.stop_reason + " (resume: no training)", flush=True)
    tr.ckpt_flush()   # 2026-11-14: let an in-flight async save land before best.json / exit
    if (out / "K4.json").exists():
        print("K4 stop: no best.json", flush=True); (out / "exit.txt").write_text("4\n"); return 4
    ok = [e for e in tr.evals if e.get("copy_gate_pass", True)]
    pool = ok or tr.evals
    best = min(pool, key=lambda e: e["bits_per_dim"])
    C.atomic_json(out / "best.json", {"step": best["step"], "bits_per_dim": best["bits_per_dim"], "ckpt": str(out / f"ema-step{best['step']:07d}.pt"),
                                      "arch": W.ARCH, "params": tr.n_params, "train_seconds": round(time.time() - t0, 1),
                                      "images_seen": best.get("images_seen"), "stop_reason": tr.stop_reason,
                                      "rule": "lowest val_monitor bits/dim among evals that passed the copy gate (pre-registered)",
                                      "no_eval_passed_gate": not ok, "time": C.now_iso()})
    print("BEST", best["step"], best["bits_per_dim"], flush=True)
    (out / "exit.txt").write_text("0\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
