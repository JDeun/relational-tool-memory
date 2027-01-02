"""R8825. Enumerate each template's legal two-cache allocations."""

from itertools import combinations

import numpy as np
import rtm_repair_memodaybudgetpair_data as data
import rtm_repair_memodaypush_data as push
import rtm_repair_memodayserve_data as serve

eq = np.testing.assert_array_equal


def allocations(mask):
    """Each row selects direct=0, copy=1 or pair=2 for eight policies."""
    eq(mask.shape, (8,))
    if not np.isin(mask, [0, 1]).all() or mask.sum() != 3:
        raise ValueError("Expected three verified policies per template")
    yield from (np.full((1, 8), arm) for arm in range(3))
    for pool in (np.flatnonzero(mask), range(8), np.flatnonzero(mask == 0)):
        triples = list(combinations(pool, 3))
        rows = np.ones((len(triples), 8), dtype=np.int64)
        for i, triple in enumerate(triples):
            rows[i, list(triple)] = 2
        yield rows


def replay(calls, weights, pred, target, wall, tokens):
    eq(calls.shape, (64,))
    eq(weights.shape, (6, 64, 3))
    eq(pred.shape, (3, 64, 4))
    eq(target.shape, (64, 4))
    for arr in (wall, tokens):
        eq(arr.shape, (3, 64))
        if not np.isfinite(arr).all() or np.any(arr < 0):
            raise ValueError("Invalid timing or token count")
    if np.any(wall <= 0):
        raise ValueError("Expected positive elapsed times")
    eq(tokens[0], 0)
    eq(tokens[2], 2 * tokens[1])
    if np.any(tokens[1] <= 0):
        raise ValueError("Expected positive single-cache token counts")
    direct, copy, pair = pred == target
    correct = direct.all(-1)
    eq(correct, direct.any(-1), err_msg="inconsistent direct source")
    verified = calls.astype(bool)
    eq(correct[verified], True, err_msg="unclean verification")
    groups = (verified, ~verified & correct, ~verified & ~correct)
    gain = [np.count_nonzero((pair & ~copy)[g]) for g in groups]
    loss = [np.count_nonzero((copy & ~pair)[g]) for g in groups]
    measures = np.stack(((pred == target).sum(-1), wall, tokens), axis=-1)
    totals = np.zeros((6, 3))
    for start in range(0, 64, 8):
        block = slice(start, start + 8)
        for k, choices in enumerate(allocations(calls[block])):
            frequencies = np.eye(3)[choices].mean(0)
            np.testing.assert_allclose(
                weights[k, block], frequencies, atol=1e-14, rtol=0
            )
            selected = measures[choices, start + np.arange(8)]
            totals[k] += selected.sum(1).mean(0)
    hits, ms, work = totals.T
    np.testing.assert_allclose(work[3:], work[3], rtol=0, atol=1e-8)
    eq(sum(gain) - sum(loss), hits[2] - hits[1])
    passed = (
        100 * (hits[3] - hits[4]) >= 512
        and 100 * ms[3] <= 102 * ms[4]
        and hits[3] * ms[4] > hits[4] * ms[3]
    )
    return {
        "hits": hits,
        "wallMs": ms,
        "tokens": work,
        "goodput": 1000 * hits / ms,
        "gain": np.asarray(gain),
        "loss": np.asarray(loss),
        "passed": passed,
    }


def report():
    weights = data.read(8823)["weights"]
    score = data.read(8824)
    eq(weights.shape, (2, 6, 64, 3))
    rows = []
    for task, (study, n) in enumerate(((serve, 8763), (push, 8813))):
        calls = study.read(n)["calls"]
        target = study.read(n + 5)["target"]
        models = []
        for i in (0, 1):
            raw = study.read(n + 2 + i)
            if task == 0:
                arrays = [raw[k][1, [0, 2, 4]] for k in ("pred", "wallMs", "tokens")]
            else:
                arrays = [raw[k][[0, 1, 3]] for k in ("timedPred", "wallMs", "tokens")]
            models.append(replay(calls, weights[task], arrays[0], target, *arrays[1:]))
        rows.append(models)
    checked = {k: np.array([[m[k] for m in task] for task in rows]) for k in rows[0][0]}
    for key, expected in checked.items():
        if expected.dtype.kind == "f":
            np.testing.assert_allclose(
                score[key], expected, rtol=1e-12, atol=0, err_msg=key
            )
        else:
            eq(score[key], expected, err_msg=key)
    return {
        "run": 8825,
        "registration": data.REG,
        "sources": [
            data.PINS[n]
            for n in (8763, 8765, 8766, 8768, 8813, 8815, 8816, 8818, 8823, 8824)
        ],
        "layout": "Full enumeration of 56 uniform and 10 unverified triples per template. Timed choices, totals, ratios and corrections by source reliability.",
    }, {"reproduced": np.ones((2, 2), dtype=bool), "passed": checked["passed"]}


if __name__ == "__main__":
    data.io.save(data.file(8825, "verify"), *report())
