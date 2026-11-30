#!/usr/bin/env python3
"""Spend ledger + cap for one big-run output dir (2026-11-05). Wall-clock based: spent = BR_SPENT_USD (anything billed before this
pipeline started, entered by hand) + sum of pipeline session seconds x BR_RATE / 3600. Never talks to any provider API, never rents,
never destroys anything: hitting the cap only makes the pipeline / trainer checkpoint, sync and exit.
Ledger: $RO/spend.json {"sessions": {sid: {"start": epoch, "seconds": float}}}; each launch of run_bigrun.sh is one session, a
background ticker refreshes its seconds every 60 s, so a killed session still counts up to its last tick.
  python bigrun/spend.py start RO              -> prints a new session id (and creates the entry)
  python bigrun/spend.py tick RO SID           -> seconds = now - start for that session
  python bigrun/spend.py usd RO                -> prints total spent USD (needs BR_RATE)
  python bigrun/spend.py check RO [EXTRA_USD]  -> exit 0 under cap / 3 if spent + reserve + EXTRA >= cap / 0 + warning if no cap
Env: MAX_USD (or BR_MAX_USD), BR_RATE ($/GPU-hour), BR_SPENT_USD (default 0), BR_SPEND_RESERVE_USD (default 0.5 h at the job's $/h: room
for the final save + sync), BR_SPEND_DIR / BR_SPEND_SID (set by run_bigrun.sh for the trainer).
2026-11-10 multi-GPU: BR_NGPU = GPUs billed for this job (default 1). The job's $/h = BR_RATE x BR_NGPU; the trainer also uses
max(BR_NGPU, its torchrun world size), so a DDP job can never be capped at the 1-GPU rate. BR_RATE stays $/GPU-hour."""
from __future__ import annotations
import json, os, sys, time, uuid
from pathlib import Path


def _ledger(ro):
    p = Path(ro) / "spend.json"
    return p, (json.loads(p.read_text()) if p.exists() else {"sessions": {}})


def _write(p, d):
    tmp = p.with_suffix(".tmp"); tmp.write_text(json.dumps(d, indent=1)); os.replace(tmp, p)


def seconds(ro, live_sid=None, now=None):
    now = time.time() if now is None else now
    _, d = _ledger(ro); tot = 0.0
    for sid, s in d["sessions"].items():
        tot += (now - s["start"]) if sid == live_sid else s.get("seconds", 0.0)
    return tot


def ngpu_env(min_gpus=1):
    v = int(os.environ.get("BR_NGPU") or "1")
    if v < 1:
        raise SystemExit(f"BR_NGPU={v}: must be >= 1")
    return max(v, int(min_gpus or 1))


class Cap:
    def __init__(self, max_usd, rate, prior, reserve, ro, sid, ngpu=1):
        self.max_usd, self.gpu_rate, self.prior, self.ro, self.sid, self.ngpu = max_usd, rate, prior, ro, sid, ngpu
        self.rate = None if rate is None else rate * ngpu          # $/h of the WHOLE job (all GPUs)
        self.reserve = reserve if reserve is not None else 0.5 * (self.rate or 0.0)
        self.on = max_usd is not None and rate is not None and ro is not None

    @classmethod
    def from_env(cls, min_gpus=1):
        e = os.environ
        mx = e.get("MAX_USD") or e.get("BR_MAX_USD"); rate = e.get("BR_RATE"); res = e.get("BR_SPEND_RESERVE_USD")
        return cls(float(mx) if mx else None, float(rate) if rate else None, float(e.get("BR_SPENT_USD") or 0.0),
                   float(res) if res else None, e.get("BR_SPEND_DIR"), e.get("BR_SPEND_SID"), ngpu_env(min_gpus))

    def spent_usd(self):
        return self.prior + seconds(self.ro, self.sid) / 3600 * self.rate

    def describe(self):
        return (f"${self.max_usd:.2f} at ${self.gpu_rate}/GPU-h x {self.ngpu} GPU = ${self.rate:.2f}/h (prior ${self.prior:.2f}, "
                f"reserve ${self.reserve:.2f})" if self.on else "OFF (MAX_USD / BR_RATE / BR_SPEND_DIR not all set)")


def main(argv):
    cmd, ro = argv[0], argv[1]
    p, d = _ledger(ro)
    if cmd == "start":
        sid = time.strftime("%Y%m%dT%H%M%S") + "-" + uuid.uuid4().hex[:6]
        d["sessions"][sid] = {"start": time.time(), "seconds": 0.0}; _write(p, d); print(sid); return 0
    if cmd == "tick":
        s = d["sessions"].get(argv[2])
        if s is not None:
            s["seconds"] = time.time() - s["start"]; _write(p, d)
        return 0
    c = Cap.from_env(); c.ro = ro; c.on = c.max_usd is not None and c.rate is not None
    if cmd == "usd":
        print(f"{c.prior + seconds(ro, c.sid) / 3600 * (c.rate or 0.0):.2f}"); return 0
    if cmd == "rate":   # $/h of the whole job (BR_RATE x BR_NGPU), for shell budget math
        print(f"{c.rate or 0.0:.6f}"); return 0
    if cmd == "check":
        extra = float(argv[2]) if len(argv) > 2 else 0.0
        if not c.on:
            print("SPEND_NOCAP MAX_USD or BR_RATE unset: no spend cap"); return 0
        usd = c.spent_usd()
        msg = f"spent ${usd:.2f} + reserve ${c.reserve:.2f} + next ${extra:.2f} vs MAX_USD ${c.max_usd:.2f} ({c.ngpu} GPU x ${c.gpu_rate}/h)"
        if usd + c.reserve + extra >= c.max_usd:
            print("SPEND_OVER " + msg); return 3
        print("SPEND_OK " + msg); return 0
    raise SystemExit(f"unknown command {cmd}")


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
