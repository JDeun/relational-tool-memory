"""R7414. Lock unchanged calibration and equal two-call decisions on API pairs."""

import numpy as np
import rtm_repair_apibind_data as src
import rtm_repair_keybudget_policy as budget

io, PINS, REG, base = src.io, src.PINS, src.REG, budget.base
DEST = src.file(7414, "policy")


def inputs():
    d = io.load(src.DEST, PINS[7411])
    raw = [io.load(src.file(n, m), PINS[n]) for n, m in enumerate(src.MODELS, 7412)]
    ref = io.load(base.DEST, PINS[7402])
    return d, raw, ref


def freeze(route, raw, selected):
    if not np.array_equal(selected, [1, 1]) or len(raw) != 2:
        raise ValueError("Expected block 1 at unit scale for both backbones")
    rows = [base.fit(route[:64, :4], r) for r in raw]
    if not np.array_equal([f["selected"] for f in rows], selected):
        raise ValueError(
            "Original calibration no longer selects the frozen intervention"
        )
    pairs = [budget.bind(r, 1, f["votes"]) for r, f in zip(raw, rows, strict=True)]
    checks = np.stack([base.old.checks(r) for r in raw])
    return {
        "votes": np.stack([y for y, t in pairs]),
        "tokens": np.stack([t for y, t in pairs]),
        "prior": np.stack([f["votes"] for f in rows]),
        "selected": selected,
        "checks": checks,
        "passed": (checks <= 1e-5).all(1),
        "threshold": np.array([0.05, 0.01, 0.01, 0.01, 0.01]),
    }


def report():
    d, raw, ref = inputs()
    return {
        "run": 7414,
        "registration": REG,
        "sources": [PINS[n] for n in (7402, 7411, 7412, 7413)],
        "layout": "Matched two-call decisions in R7408 order. Calibration rows only retrace selection and ridge. Held-out API logits never select an intervention.",
    }, freeze(d["route"], raw, ref["selected"])


if __name__ == "__main__":
    io.save(DEST, *report())
