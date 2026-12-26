"""R7137. Replay the learned signal, geometry, and decisions independently."""

import numpy as np
import rtm_repair_freshtrust_score as score
from rtm_repair_freshtrust_check import audit
from rtm_repair_freshtrust_counts import totals
from rtm_repair_reliant_verify import checks

p = score.p
src, io, PINS = p.src, p.io, p.PINS
DEST = src.file(7137, "verify")


def compare(fixed, j, result):
    clean, damaged, reads, writes, extra, restore, signal = result
    for k, x in (
        ("choice", clean),
        ("damaged", damaged),
        ("extra", extra),
        ("restore", restore),
    ):
        if not np.array_equal(x, fixed[k][j]):
            raise ValueError(f"Changed {k}")
    diff = abs(fixed["signal"] - signal).max()
    if diff > 1e-8 or not np.array_equal(
        p.base.vote(signal), p.base.vote(fixed["signal"])
    ):
        raise ValueError("Changed signed strength")
    return reads, writes, diff


def report():
    data = io.load(src.DEST, PINS[7132])
    fixed = io.load(p.DEST, PINS[7135])
    result = io.load(score.DEST, PINS[7136])
    measured = []
    pairs = []
    for j, name in enumerate(src.MODELS):
        raw = io.load(src.file(7133 + j, name), PINS[7133 + j])
        measured.append(compare(fixed, j, audit(data, raw)))
        pairs.append(checks(raw, data["index"][:, 0]))
    errors, writes, difference = (np.stack(v) for v in zip(*measured, strict=True))
    a = np.stack(pairs)
    passed = (
        (a[:, :3] <= 0.002).all(1)
        & (a[:, 3:6] == 0).all(1)
        & (fixed["errors"] <= [1e-8, 0, 1e-8, 0]).all(1)
        & (fixed["restore"] <= [0.002, 0]).all(1)
    )
    if not np.array_equal(a, fixed["checks"]) or not np.array_equal(
        passed, fixed["passed"]
    ):
        raise ValueError("Changed restoration flag")
    independent = totals(fixed["choice"], data["index"], passed)
    if set(result) != set(independent) or any(
        not np.array_equal(value, result[k]) for k, value in independent.items()
    ):
        raise ValueError("Different counts or verdicts")
    return {
        "run": 7137,
        "registration": src.REG,
        "sources": [PINS[i] for i in range(7132, 7137)],
        "layout": "Physical early updates from frozen states, late measurements against intended projections and independent strength checks through all 19 stages. Reconstructed choices counted across conditions, not independent trials.",
    }, {
        "matched": np.array(sum(fixed[k].size for k in ("choice", "damaged", "extra"))),
        "passed": passed,
        "checks": a,
        "last": fixed["restore"],
        "reads": errors,
        "writes": writes,
        "signal": difference,
        "both": independent["both"],
    }


if __name__ == "__main__":
    io.save(DEST, *report())
