"""R7122. Replay all recorded states and count decisions with integer arithmetic."""

import numpy as np
import rtm_repair_farbank_score as score
from rtm_repair_farbank_check import audit
from rtm_repair_reliant_verify import checks, verify_counts

p = score.p
src = score.src
io, PINS = p.io, p.PINS
DEST = src.file(7122, "verify")


def validate(fixed, idx, recovered):
    clean, damaged, reads, writes, extra, restore = recovered
    for key, value in zip(
        ("choice", "damaged", "extra", "restore"),
        (clean, damaged, extra, restore),
        strict=True,
    ):
        if not np.array_equal(fixed[key][idx], value):
            raise ValueError(f"Disagreement in {key}")
    return reads, writes


def report():
    data = io.load(src.DEST, PINS[7117])
    fixed = io.load(p.DEST, PINS[7120])
    summary = io.load(score.DEST, PINS[7121])
    writes, reads, pairs = [], [], []
    for j, name in enumerate(src.MODELS):
        raw = io.load(src.file(7118 + j, name), PINS[7118 + j])
        error, geometry = validate(fixed, j, audit(data, raw))
        writes.append(geometry)
        reads.append(error)
        pairs.append(checks(raw, data["index"][:, 0]))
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
        raise ValueError("Restoration check mismatch")
    errors = verify_counts(
        fixed["choice"], fixed["damaged"], data["index"], passed, summary
    )
    return {
        "run": 7122,
        "registration": src.REG,
        "sources": [PINS[i] for i in range(7117, 7122)],
        "layout": "R7113 replay including actual signed singleton decisions and a second restoration. Physical late writes checked against recorded summaries. Matched counts decisions across methods, not independent samples.",
    }, {
        "writes": np.stack(writes),
        "reads": np.stack(reads),
        "matched": np.array(sum(fixed[k].size for k in ("choice", "damaged", "extra"))),
        "passed": passed,
        "checks": a,
        "last": fixed["restore"],
        "countErrors": errors,
        "both": summary["both"],
    }


if __name__ == "__main__":
    io.save(DEST, *report())
