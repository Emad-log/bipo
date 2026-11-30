"""Preemption-safe checkpointing for the big-run trainer (2026-11-14, after the first B200 cloud test).

Why: a b300 ckpt-latest.pt (model + EMA + AdamW) is ~4.8 GB and took 78.8 s to write to a 100 GiB network SSD, longer than the
60 s between a preemption's SIGTERM and its SIGKILL, so the old "save on SIGTERM" never finished. Now:
  * save() takes a CPU snapshot of the state at the step boundary (a GPU->host copy, ~1-2 s for 4.8 GB) and hands it to ONE background
    writer thread; training continues while it writes.
  * writer: with a local dir (--ckpt-local, fast NVMe / local disk), torch.save -> LOCAL/ckpt-step<N>.pt (tmp + fsync + rename), then copy
    -> OUT/ckpt-latest.pt (tmp + fsync + rename) on the persistent disk, where nb_guard / ckpt_sync.sh pick it up. Without a local dir it
    writes OUT/ckpt-latest.pt directly (tmp + fsync + rename). A file that is not renamed is never used, so a kill at any point leaves
    the previous complete checkpoint in place.
  * periodic saves can be time based (--save-every-min); a save that comes due while the previous one is still writing is skipped.
  * on SIGTERM the trainer does NOT start a new save: it waits (BR_TERM_FLUSH_S, default 30 s) for an in-flight write to land, then
    exits 143. Work lost per preemption <= save interval + the time a save needs to become durable.
  * resume picks the newest COMPLETE checkpoint among OUT/ckpt-latest.pt and LOCAL/ckpt-step*.pt (each read via mmap for its step;
    unreadable files are skipped).
Rank 0 only: other DDP ranks never construct snapshots (save() returns before). No collectives here.
"""
from __future__ import annotations
import copy, json, os, re, shutil, threading, time
from pathlib import Path

import numpy as np
import torch

KEEP_LOCAL = int(os.environ.get("BR_CKPT_KEEP_LOCAL", "2"))
# TEST ONLY (smoke/test_ckpt_async.py): bytes/s throttles that stand in for a slow network SSD, so a SIGTERM can land mid-write
_SLOW_SAVE = float(os.environ.get("BR_CKPT_TEST_SLOW_SAVE_BPS", "0") or 0)
_SLOW_COPY = float(os.environ.get("BR_CKPT_TEST_SLOW_COPY_BPS", "0") or 0)


class _Slow:
    def __init__(self, fh, bps):
        self.fh, self.bps = fh, bps

    def write(self, b):
        n = self.fh.write(b)
        if self.bps:
            time.sleep(len(b) / self.bps)
        return n

    def flush(self):
        self.fh.flush()

    def __getattr__(self, k):
        return getattr(self.fh, k)


def _snap(o):
    """Deep copy with every tensor detached and copied to host memory (so the live training state can move on)."""
    if isinstance(o, torch.Tensor):
        return o.detach().to("cpu", copy=True)
    if isinstance(o, np.ndarray):
        return o.copy()
    if isinstance(o, dict):
        return {k: _snap(v) for k, v in o.items()}
    if isinstance(o, list):
        return [_snap(v) for v in o]
    if isinstance(o, tuple):
        return tuple(_snap(v) for v in o)
    return copy.deepcopy(o)


def _fsync_dir(d: Path):
    try:
        fd = os.open(str(d), os.O_RDONLY)
        try:
            os.fsync(fd)
        finally:
            os.close(fd)
    except OSError:
        pass


def atomic_torch_save(obj, path: Path):
    tmp = path.with_suffix(path.suffix + ".tmp")
    with tmp.open("wb") as fh:
        torch.save(obj, _Slow(fh, _SLOW_SAVE) if _SLOW_SAVE else fh); fh.flush(); os.fsync(fh.fileno())
    os.replace(tmp, path); _fsync_dir(path.parent)


def atomic_copy(src: Path, dst: Path, chunk=64 << 20):
    tmp = dst.with_suffix(dst.suffix + ".tmp")
    with src.open("rb") as fi, tmp.open("wb") as fo:
        shutil.copyfileobj(fi, _Slow(fo, _SLOW_COPY) if _SLOW_COPY else fo, (256 << 10) if _SLOW_COPY else chunk)
        fo.flush(); os.fsync(fo.fileno())
    os.replace(tmp, dst); _fsync_dir(dst.parent)


def _atomic_json(path: Path, obj):
    tmp = path.with_suffix(path.suffix + ".tmp"); tmp.write_text(json.dumps(obj)); os.replace(tmp, path)


_STEP_RE = re.compile(r"ckpt-step(\d+)\.pt$")


def ckpt_step(path: Path):
    """Step stored in a complete checkpoint, or None if it can't be read (partial / corrupt / missing)."""
    try:
        ck = torch.load(path, map_location="cpu", weights_only=False, mmap=True)
        s = int(ck["step"]); del ck; return s
    except Exception:
        return None


def candidates(given: Path | None, local: Path | None):
    """[(step, path)] newest first. Ties prefer the persistent copy (given) over the local one."""
    c = []
    if given is not None and Path(given).is_file():
        s = ckpt_step(Path(given))
        if s is not None:
            c.append((s, 1, Path(given)))
    if local is not None and Path(local).is_dir():
        for p in Path(local).glob("ckpt-step*.pt"):
            s = ckpt_step(p)
            if s is not None:
                c.append((s, 0, p))
    c.sort(key=lambda t: (t[0], t[1]), reverse=True)
    return [(s, p) for s, _, p in c]


class AsyncCkpt:
    def __init__(self, out: Path, local: Path | None = None, log=print):
        self.out = Path(out); self.local = Path(local) if local else None; self.log = log
        if self.local:
            self.local.mkdir(parents=True, exist_ok=True)
        self.th = None; self.inflight_step = None; self.durable_step = None; self.error = None; self.last_submit_t = time.time()
        self.skipped = 0

    # ---- state
    def busy(self):
        return self.th is not None and self.th.is_alive()

    def wait(self, timeout=None):
        """Wait for the in-flight write. True = nothing in flight any more."""
        if self.th is not None:
            self.th.join(timeout)
        return not self.busy()

    # ---- submit
    def submit(self, ck: dict, step: int, mode: str = "async"):
        """mode: async = skip if a write is in flight; queue = wait for the in-flight one, then write async; block = write and wait."""
        if self.busy():
            if mode == "async":
                self.skipped += 1
                self.log(f"CKPT_SKIP step {step}: previous save (step {self.inflight_step}) still writing")
                return False
            self.wait()
        t0 = time.time(); snap = _snap(ck); ts = time.time() - t0
        self.last_submit_t = time.time(); self.inflight_step = step
        self.th = threading.Thread(target=self._write, args=(snap, step, ts), name=f"ckpt-{step}", daemon=True)
        self.th.start()
        if mode == "block":
            self.wait()
        return True

    def _write(self, snap, step, ts):
        t0 = time.time(); dst = self.out / "ckpt-latest.pt"
        try:
            if self.local:
                lp = self.local / f"ckpt-step{step:09d}.pt"
                atomic_torch_save(snap, lp); tl = time.time() - t0
                del snap
                self._prune_local(keep=lp)
                atomic_copy(lp, dst)
            else:
                atomic_torch_save(snap, dst); tl = None
                del snap
            tp = time.time() - t0
            self.durable_step = step
            _atomic_json(self.out / "ckpt-latest.json", {"step": step, "bytes": dst.stat().st_size, "time": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                                                         "snapshot_s": round(ts, 2), "local_s": None if tl is None else round(tl, 1),
                                                         "durable_s": round(tp, 1), "local_dir": str(self.local) if self.local else None})
            self.log(f"CKPT_DURABLE step {step} snapshot {ts:.1f}s local {'-' if tl is None else f'{tl:.1f}s'} durable {tp:.1f}s "
                     f"({dst.stat().st_size / 1e9:.2f} GB)")
        except Exception as exc:   # never kill training over a failed save; the previous complete checkpoint is still in place
            self.error = f"{type(exc).__name__}: {exc}"
            self.log(f"CKPT_ASYNC_FAIL step {step}: {self.error}")

    def _prune_local(self, keep: Path):
        ps = sorted(self.local.glob("ckpt-step*.pt"))
        for p in ps[:-KEEP_LOCAL] if KEEP_LOCAL > 0 else ps:
            if p != keep:
                try:
                    p.unlink()
                except OSError:
                    pass
        for p in self.local.glob("ckpt-step*.pt.tmp"):
            if p.with_suffix("") != keep:
                try:
                    p.unlink()
                except OSError:
                    pass
