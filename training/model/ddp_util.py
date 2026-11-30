#!/usr/bin/env python3
"""Single-node multi-GPU support for the t2i trainer stack (2026-11-10). Used by train_t2i_coco.Trainer; a no-op without torchrun.
  torchrun --standalone --nproc_per_node=N model/train_hn.py ...     (bigrun/trainpy.sh does this when BR_NGPU > 1)
Rules (see internal multi-GPU notes):
  * WORLD_SIZE unset or 1 -> Dist.on = False, nothing here touches torch.distributed, the trainer runs exactly as before.
  * Data: every rank draws the SAME global batch (same np_rng, same permutation) and keeps its own contiguous slice, so the data
    position in a checkpoint is global and a run resumes at ANY world size. Global batch (--batch) and LR are unchanged.
  * Only rank 0 writes files (checkpoints, evals, status, stop files) and prints; other ranks write to OUT/.rank<r>/ (stdout.log).
  * Stop decisions (spend cap, eval rules, K4/KC, SIGTERM) are agreed on every optimizer step over a gloo control group, so all
    ranks stop on the same step. Collectives: NCCL (or gloo on CPU) for gradients, gloo for control (long timeout: rank 0 evals
    while the others wait).
  * SIGTERM / SIGINT (spot preemption: 60 s) while training: finish the current step, rank 0 saves ckpt-latest.pt, all exit 143.
    A second signal, or one outside the training loop, kills at once (default action).
Env: BR_DDP_TIMEOUT_S (gradient group, default 3600), BR_DDP_CTL_TIMEOUT_S (control group, default 14400)."""
from __future__ import annotations
import datetime, os, signal, sys
from pathlib import Path

PREEMPT_EXIT = 143


class _Term:
    """SIGTERM/SIGINT latch. armed=True only inside the training loop (the loop checks .flag every step)."""
    def __init__(self):
        self.flag = 0; self.armed = False; self.installed = False; self.signum = None

    def _handler(self, signum, frame):
        if self.armed and not self.flag:
            self.flag = 1; self.signum = signum
            try:
                os.write(2, f"TERM_RECEIVED signal {signum}: finishing this step, then checkpoint + exit {PREEMPT_EXIT}\n".encode())
            except Exception:
                pass
            return
        if self.armed and signum == signal.SIGTERM:
            # repeated SIGTERM while the save is pending: ignore. A preemption delivers several (systemd's control-group kill
            # reaches every rank AND torchrun, which forwards its own); the hard stop is the SIGKILL that follows (spot: 60 s)
            return
        signal.signal(signum, signal.SIG_DFL); os.kill(os.getpid(), signum)   # not training, or a 2nd Ctrl-C: die now

    def install(self):
        if self.installed:
            return
        try:
            for s in (signal.SIGTERM, signal.SIGINT):
                signal.signal(s, self._handler)
            self.installed = True
        except ValueError:   # not the main thread
            pass


TERM = _Term()


class Dist:
    def __init__(self):
        e = os.environ
        self.world = int(e.get("WORLD_SIZE", "1")); self.rank = int(e.get("RANK", "0")); self.local = int(e.get("LOCAL_RANK", "0"))
        self.on = self.world > 1; self.ctl = None; self.backend = None
        self.is_main = self.rank == 0

    def init(self, device_type):
        """device_type 'cuda' -> NCCL + cuda:LOCAL_RANK; 'cpu' -> gloo (tests). Returns the device string for this rank."""
        if not self.on:
            return None
        import torch, torch.distributed as dist
        if not dist.is_initialized():
            self.backend = "nccl" if device_type == "cuda" else "gloo"
            if device_type == "cuda":
                torch.cuda.set_device(self.local)
            to = datetime.timedelta(seconds=float(os.environ.get("BR_DDP_TIMEOUT_S", "3600")))
            kw = {"device_id": torch.device("cuda", self.local)} if device_type == "cuda" else {}
            try:
                dist.init_process_group(self.backend, timeout=to, **kw)
            except TypeError:
                dist.init_process_group(self.backend, timeout=to)
        cto = datetime.timedelta(seconds=float(os.environ.get("BR_DDP_CTL_TIMEOUT_S", "14400")))
        self.ctl = dist.new_group(backend="gloo", timeout=cto)
        return f"cuda:{self.local}" if device_type == "cuda" else "cpu"

    # ---- control plane (gloo, CPU tensors / objects)
    def max_flags(self, flags):
        if not self.on:
            return list(flags)
        import torch, torch.distributed as dist
        t = torch.tensor([int(f) for f in flags], dtype=torch.int64)
        dist.all_reduce(t, op=dist.ReduceOp.MAX, group=self.ctl)
        return [int(x) for x in t]

    def sum_ints(self, vals):
        if not self.on:
            return list(vals)
        import torch, torch.distributed as dist
        t = torch.tensor([int(v) for v in vals], dtype=torch.int64)
        dist.all_reduce(t, op=dist.ReduceOp.SUM, group=self.ctl)
        return [int(x) for x in t]

    def bcast(self, obj, src=0):
        if not self.on:
            return obj
        import torch.distributed as dist
        box = [obj if self.rank == src else None]
        dist.broadcast_object_list(box, src=src, group=self.ctl)
        return box[0]

    def gather(self, obj):
        if not self.on:
            return [obj]
        import torch.distributed as dist
        out = [None] * self.world
        dist.all_gather_object(out, obj, group=self.ctl)
        return out

    def barrier(self):
        if self.on:
            import torch.distributed as dist
            dist.barrier(group=self.ctl)

    def finish(self):
        if self.on:
            import torch.distributed as dist
            if dist.is_initialized():
                try:
                    dist.barrier(group=self.ctl); dist.destroy_process_group()
                except Exception:
                    pass

    def quiet_stdout(self, out_dir):
        """Rank > 0: stdout -> OUT/.rank<r>/stdout.log (stderr stays shared so errors still show)."""
        if self.on and not self.is_main:
            d = Path(out_dir); d.mkdir(parents=True, exist_ok=True)
            sys.stdout = open(d / "stdout.log", "a", buffering=1)


_D = None


def get():
    global _D
    if _D is None:
        _D = Dist()
    return _D
