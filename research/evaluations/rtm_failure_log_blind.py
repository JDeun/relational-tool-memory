"""R5824. Expose only histories, match records and log symbols to policy selection."""

import numpy as np
import rtm_failure_log_calibration as source
import rtm_regex_adaptive as cause

REG = source.REG
DEST = source.io.ROOT / "rtm-autoresearch-5824-failure-log-blind.json"
CELLS = ("stable", "null", "switch4", "switch7")
N = 8192


def generate(seed=582102):
    rng = np.random.default_rng(seed)
    tool, cell, _ = np.indices((4, 4, N // 16)).reshape(3, N)
    high = rng.random(N) < 0.5
    steady = np.where(high, 0.88, 0.65)
    old = np.select(
        (cell == 0, cell == 1), (steady, 0.5), default=np.where(high, 0.92, 0.12)
    )
    current = np.where(cell < 2, old, np.where(high, 0.12, 0.92))
    cut = np.where(cell == 2, 4, 7)
    flags = rng.random((N, 8)) < np.where(
        np.arange(8) < cut[:, None], old[:, None], current[:, None]
    )
    # New draws from the shifted R5802 mixture. No test cause probabilities
    # or sources of corruption are included in the policy input.
    alpha = rng.choice([0.18, 1.7], 8 * N)
    change = rng.choice([0, 3, 9], 8 * N, p=[0.5, 0.25, 0.25])
    h, p, _ = cause.sample(rng, alpha, change)
    law = p.reshape(N, 8, 3)
    order = rng.random(N) < 0.5
    past = rng.random((N, 8)) >= law[:, :, 0]
    diagnostic = past ^ (rng.random((N, 8)) >= current[:, None])
    log = diagnostic ^ (~order[:, None])
    perm = rng.permutation(N)
    public = {
        "tool": tool + 4,
        "flags": flags,
        "history": h.reshape(N, 8, 12),
        "log": log,
    }
    hidden = {
        "cell": cell,
        "old": old,
        "current": current,
        "order": order,
        "diagnostic": diagnostic,
        "law": law,
        "past": past,
    }
    return tuple({k: a[perm] for k, a in v.items()} for v in (public, hidden))


def report():
    public, _ = generate()
    return (
        {
            "run": 5824,
            "registration": REG,
            "seed": 582102,
            "groups": N,
            "tools": source.fresh.NAMES,
            "axes": "tool=batch; flags=batch,8 earlier matches; history=batch,item,12 audit results; log=batch,item, each symbol indexes original error pair",
        },
        public,
    )


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Assertions required")
    source.io.save(DEST, *report())
