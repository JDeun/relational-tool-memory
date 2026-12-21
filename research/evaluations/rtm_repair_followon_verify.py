"""R7146. Independent hidden write, choice and count reconstruction."""

import numpy as np
import rtm_repair_followon_score as score
from rtm_repair_followon_check import audit
from rtm_repair_followon_counts import totals
from rtm_repair_reliant_audit import _vote
from rtm_repair_reliant_verify import checks

p = score.p
src, io, PINS = p.src, p.io, p.PINS
DEST = src.file(7146, "verify")


def compare(fixed, j, result, raw, group):
    initial, errs, top = result
    clean, damaged, reads, writes, extra, restore, signal = initial
    x = raw["logits"].astype(float)
    gap = x[..., 0] - x[..., 1]
    early = gap[36, :, 0] - gap[36, :, 1]
    outside = _vote(early + np.array([1, 4, 16, 64])[:, None] * signal[0])
    choices = np.vstack([clean, top[[0, 17, 18, 19]], outside])
    late = np.vstack([clean[3], top[8:15]])
    changed = group == 2
    expected = np.stack([x[19].copy(), x[19], x[19]])
    expected[0, changed] = x[20, changed]
    votes = np.stack([np.where(changed, top[1], top[0]), top[0], top[0]])
    repair = np.array(
        [
            np.max(abs(expected - x[[34, 35, 39]])),
            np.count_nonzero(votes != top[[15, 16, 20]]),
        ]
    )
    for k, value in (
        ("choice", choices),
        ("damaged", damaged),
        ("extra", extra),
        ("restore", restore),
        ("residual", top[:8]),
        ("late", late),
        ("repair", repair),
    ):
        if not np.array_equal(value, fixed[k][j]):
            raise ValueError(f"Changed {k}")
    diff = abs(fixed["signal"] - signal).max()
    if diff > 1e-8 or not np.array_equal(_vote(signal), _vote(fixed["signal"])):
        raise ValueError("Changed signed strength")
    return reads, writes, diff, errs


def replay(source, start, decisions, scores):
    data = io.load(source.DEST, PINS[start])
    fixed = io.load(decisions, PINS[start + 3])
    result = io.load(scores, PINS[start + 4])
    measured = []
    pairs = []
    for j, name in enumerate(source.MODELS):
        raw = io.load(source.file(start + 1 + j, name), PINS[start + 1 + j])
        measured.append(compare(fixed, j, audit(data, raw), raw, data["index"][:, 0]))
        pairs.append(checks(raw, data["index"][:, 0]))
    errors, writes, difference, extra = (
        np.stack(v) for v in zip(*measured, strict=True)
    )
    a = np.stack(pairs)
    passed = (
        (a[:, :3] <= 0.002).all(1)
        & (a[:, 3:6] == 0).all(1)
        & (fixed["errors"] <= [1e-8, 0, 1e-8, 0]).all(1)
        & (fixed["restore"] <= [0.002, 0]).all(1)
        & (fixed["repair"] <= [0.002, 0]).all(1)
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
        "matched": np.array(
            sum(
                fixed[k].size
                for k in ("choice", "damaged", "extra", "residual", "late")
            )
        ),
        "passed": passed,
        "checks": a,
        "last": fixed["restore"],
        "reads": errors,
        "writes": writes,
        "extraWrites": extra,
        "repair": fixed["repair"],
        "signal": difference,
        "both": independent["both"],
    }


def report():
    return {
        "run": 7146,
        "registration": src.REG,
        "sources": [PINS[i] for i in range(7141, 7146)],
        "layout": "Physical early updates from frozen states, late measurements against intended projections and independent strength checks through all 40 stages. Reconstructed choices counted across conditions, not independent trials.",
    }, replay(src, 7141, p.DEST, score.DEST)


if __name__ == "__main__":
    io.save(DEST, *report())
