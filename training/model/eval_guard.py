"""Eval interrupt + timeout (2026-11-14, round 2). Used by train_t2i_cub.CubTrainer.evaluate, train_hn.HnTrainer.evaluate and
hn_sample.sample_hn (checked every CHECK_EVERY sampled bytes, ~1 s on a GPU).
  SIGTERM during an in-loop eval (spot preemption): DD.TERM.flag is set by the handler -> check() raises EvalAbort -> the eval is
      dropped (no EMA snapshot, no checkpoint, no evals row) -> the training loop goes straight to preempt_exit (exit 143). A resume
      re-runs that eval (P4xTrainer._resume_eval_check).
  Timeout: BR_EVAL_TIMEOUT_S (default 1800 on CUDA, 0 = off on CPU) from the start of the eval. Only the SAMPLING part can time out
      (bits/dim is a bounded number of forwards): check(sampling=True) raises EvalTimeout, the sample metrics of that eval are None
      (eval_timeout recorded, copy gate counted as not passed), and the eval still writes its snapshot + checkpoint as usual."""
from __future__ import annotations
import os, time

CHECK_EVERY = 256


class EvalAbort(Exception):
    """SIGTERM during an eval: drop the eval, exit through preempt_exit."""


class EvalTimeout(Exception):
    """Sampling ran past BR_EVAL_TIMEOUT_S."""


class _State:
    deadline = None; t0 = None; timeout_s = 0.0

    @staticmethod
    def term():
        try:
            import ddp_util as DD
            return bool(DD.TERM.flag)
        except Exception:   # noqa: BLE001
            return False


S = _State()


def default_timeout(cuda):
    v = os.environ.get("BR_EVAL_TIMEOUT_S")
    return float(v) if v not in (None, "") else (1800.0 if cuda else 0.0)


def start(timeout_s):
    S.t0 = time.time(); S.timeout_s = float(timeout_s or 0); S.deadline = S.t0 + S.timeout_s if S.timeout_s > 0 else None


def stop():
    S.deadline = None; S.t0 = None


def check(where="", sampling=False):
    if S.term():
        raise EvalAbort(f"SIGTERM during eval ({where})")
    if sampling and S.deadline is not None and time.time() > S.deadline:
        raise EvalTimeout(f"eval sampling past BR_EVAL_TIMEOUT_S={S.timeout_s:g}s ({where})")


def rows(cuda):
    """Rows per sampler call (CFG doubles them: rows 256 = 128 captions). The hnet sampler is bound by per-byte kernel launches, not
    by batch, so one big call is ~as fast as one small one. BR_EVAL_ROWS overrides; default 256 on CUDA, 128 (the old value) on CPU."""
    v = os.environ.get("BR_EVAL_ROWS")
    return int(v) if v else (256 if cuda else 128)
