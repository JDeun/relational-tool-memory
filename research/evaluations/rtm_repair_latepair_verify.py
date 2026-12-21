"""R7191. Replay marker projections, late interventions and control selection."""

import numpy as np
import rtm_repair_latepair_score as score
from rtm_repair_latepair_check import _prefix, check, original
from rtm_repair_latepair_counts import clean

p, io, PINS, src = score.p, score.io, score.PINS, score.src
DEST = src.file(7191, "verify")


def verify(result, expected, passed, risk=None):
    clean_run = risk is None
    safe = True
    if not clean_run:
        safe = risk[1] - risk[6] >= 0.01 - 1e-12 and risk[6] <= risk[:5].min() + 1e-12
    for i in (0, 46):
        key = f"delta{i}"
        subset = f"leave{i}"
        if clean_run:
            off = expected["mean"][:, 50 + i] - expected["mean"][:, 0]
            expected[key] = np.column_stack((expected[key], off))
            expected[subset] = np.concatenate(
                (expected[subset], expected.pop(f"off{i}")[..., None]), -1
            )
        cut = np.full(expected[key].shape, 0.01)
        if clean_run:
            cut[:, -1] = 0.03
        expected[f"accepted{i}"] = (
            (expected[key] + 1e-12 >= cut)
            & np.all(expected[subset] > 1e-12, axis=0)
            & passed[:, None]
            & safe
        )
    expected["both"] = np.array([expected[f"accepted{i}"].all() for i in (0, 46)])
    if result.keys() != expected.keys():
        raise ValueError("Inconsistent fields")
    for k, x in expected.items():
        if x.shape != result[k].shape or not np.allclose(
            x, result[k], atol=1e-12, rtol=0
        ):
            raise ValueError(f"Difference in {k}")


def totals(choice, index):
    result = clean(choice, index)
    for i in (0, 46):
        diff = (choice[:, 50 + i] - choice[:, 0]) * (0.5 - index[:, 2])
        result[f"off{i}"] = np.stack(
            [diff[:, index[:, 0] != j].mean(1) for j in range(8)]
        )
    return result


def panel_results(data, fixed, result, raws):
    votes = []
    restored = []
    for j, raw in enumerate(raws):
        bank = check(data, raw)
        previous, _, checks, _, _ = original.audit(data, _prefix(raw))
        v = np.concatenate((previous, bank[0]))
        if not np.array_equal(fixed["bank"][j], bank) or not np.array_equal(
            fixed["choice"][j], v
        ):
            raise ValueError("Different votes")
        log = raw["logits"].astype(float)
        expected = log[[6, 6, 28, 28]]
        local = data["index"][:, 0] == 2
        expected[0, local] = log[15, local]
        expected[2, local] = log[29, local]
        err = abs(log[40:] - expected).max()

        def decisions(x):
            diff = x[..., 0] - x[..., 1]
            return original.ref._vote(diff[..., 0] - diff[..., 1])

        changed = np.count_nonzero(decisions(log[40:]) != decisions(expected))
        diagnostic = np.r_[checks[:3], err, checks[3:], changed]
        if not np.array_equal(fixed["checks"][j], diagnostic):
            raise ValueError("Different restoration statistics")
        restored.append(diagnostic[:4].max() <= 0.002 and not diagnostic[4:].any())
        votes.append(v)
    passed = np.asarray(restored, dtype=bool)
    if not np.array_equal(fixed["passed"], passed):
        raise ValueError("Inconsistent restoration flag")
    verify(result, totals(np.stack(votes), data["index"]), passed)
    return {
        "matched": np.array([fixed["choice"].size, fixed["bank"].size]),
        "checks": fixed["checks"],
        "passed": passed,
        "both": result["both"],
    }


def report():
    data = io.load(src.DEST, PINS[7186])
    fixed = io.load(p.DEST, PINS[7189])
    result = io.load(score.DEST, PINS[7190])
    raws = (
        io.load(src.file(7187 + j, name), PINS[7187 + j])
        for j, name in enumerate(src.MODELS)
    )
    return {
        "run": 7191,
        "registration": p.REG,
        "sources": [PINS[n] for n in range(7186, 7191)],
        "layout": "Rebuilt all 44 interventions, both sets of signed decisions, restoration and leave-one-tool-out selection.",
    }, panel_results(data, fixed, result, raws)


if __name__ == "__main__":
    io.save(DEST, *report())
