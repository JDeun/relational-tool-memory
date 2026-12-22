"""R7444. Use a model only where two observed execution relations do not agree."""

import numpy as np
import rtm_repair_apimemo_policy as base

io, PINS = base.io, base.PINS
REG = "626f2415a7c33a215243d0853f9b9ca18ea5b974"


def file(n, label):
    return io.ROOT / f"rtm-autoresearch-{n}-prefix-repair-memofallback-{label}.json"


DEST = file(7444, "policy")


def freeze(f):
    votes = f["votes"]
    if votes.shape != (2, 32, 2, 2, 17) or not np.isin(votes, [-1, 0, 1]).all():
        raise ValueError("Missing paired decisions")
    x, y, both = [votes[..., k] for k in (13, 14, 15)]
    use = x * y != 1
    if np.any(both[~use] != x[~use]):
        raise ValueError("Inconsistent direct average")
    choices = votes[..., [4, 15, 1, 2, 3, 5, 0]]
    return {
        "use": use,
        "vote": np.where(use[..., None], choices, both[..., None]).astype(np.int8),
        "threshold": np.full(6, 0.01),
        "passed": f["passed"],
    }


def report():
    return {
        "run": 7444,
        "registration": REG,
        "sources": [PINS[7438]],
        "layout": "Fallback only when observed relation votes disagree or tie. Frozen joint fallback, direct mean, text, individual, residual, text plus residual, neutral.",
    }, freeze(io.load(base.DEST, PINS[7438]))


if __name__ == "__main__":
    io.save(DEST, *report())
