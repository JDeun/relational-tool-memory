"""R7359. Reconstruct the finite grammar and two partial-output controls."""

import numpy as np
from rtm_repair_ruleprobe_verify_programs import (
    _SIGNS,
    _design,
    _pairs,
    _programs,
    _scores,
)


def _credit(predicted, target):
    k = sum(a == b for a, b in zip(predicted.split(), target, strict=True))
    return 2**k - 1


def _partial(pairs, examples, exact):
    """Count matching positions only if no candidate can explain the full output."""
    weights = np.array(
        [[7 if s == code else 1 for _, _, s in pairs] for code in _SIGNS]
    )
    scores = np.stack((exact, exact))
    for j, (x, y) in enumerate(examples):
        values = _programs(x)
        if any(y == values[a] or y == values[b] for a, b, _ in pairs):
            continue
        wanted = y.split()
        if len(wanted) != 3 or any(len(z) != 3 or not z.isdecimal() for z in wanted):
            raise ValueError("Expected three response fields")
        for mode, target in enumerate((wanted, wanted[1:] + wanted[:1])):
            mass = weights @ np.array(
                [
                    [_credit(values[a], target), _credit(values[b], target)]
                    for a, b, _ in pairs
                ]
            )
            left, right = mass.T
            denom = left + right
            scores[mode, :, j] = np.divide(
                left - right, denom, where=denom > 0, out=np.zeros(4)
            )
    return scores


def verify(data):
    """Check selected probe answers and signed evidence without query labels."""
    from rtm_repair_rulefresh_tools import execute

    route = np.asarray(data["index"])[:, :2]
    if (
        route.shape != (128, 2)
        or route.dtype.kind not in "iu"
        or not np.isin(route[:, 0], range(8)).all()
        or not np.isin(route[:, 1], (0, 1)).all()
    ):
        raise ValueError("Invalid request routing")
    slots = route @ np.array([2, 1])
    if not np.array_equal(np.sort(slots), np.repeat(np.arange(16), 8)):
        raise ValueError("Unbalanced request routing")
    for key, shape in (
        ("historyExample", (64, 2)),
        ("example", (128, 2)),
        ("probes", (16, 4)),
        ("chosen", (16, 3)),
        ("observed", (16, 3, 2)),
        ("counts", (16,)),
        ("collision", (16, 4)),
        ("score", (7, 4, 128)),
        ("soft", (4, 128)),
        ("placebo", (4, 128)),
    ):
        if data[key].shape != shape:
            raise ValueError(f"Invalid shape for {key}")

    random = np.random.default_rng(733904).integers(4, size=16)
    swap = np.random.default_rng(733905).integers(2, size=(16, 2))
    first = np.arange(64).reshape(16, 4)[:, :2] + 2 * swap
    if "reindex" in data:
        np.testing.assert_array_equal(data["reindex"], first)
    scores = np.empty((7, 4, 128))
    partial = np.empty((2, 4, 128))
    for slot in range(16):
        # Enumerate the shuffled observations before restoring their signs.
        order = np.concatenate((first[slot], first[slot] ^ 2))
        signs = 1 - 2 * swap[slot]
        pairs = [
            (left, right, tuple(signs * direction))
            for left, right, direction in _pairs(data["historyExample"][order])
        ]
        probes = data["probes"][slot]
        outcomes, collision = _design(probes, pairs)
        chosen = (0, random[slot], collision.index(min(collision)))
        np.testing.assert_equal(data["counts"][slot], len(pairs))
        np.testing.assert_array_equal(data["collision"][slot], collision)
        np.testing.assert_array_equal(data["chosen"][slot], chosen)
        observed = [
            [execute(slot // 2, side, probes[i]) for side in (0, 1)] for i in chosen
        ]
        np.testing.assert_array_equal(data["observed"][slot], observed)
        current = slots == slot
        examples = data["example"][current]
        exact = _scores(pairs, outcomes, chosen, observed, examples)
        scores[:, :, current] = exact
        partial[:, :, current] = _partial(pairs, examples, exact[0])
    error = 0.0
    for key, expected in (
        ("score", scores),
        ("soft", partial[0]),
        ("placebo", partial[1]),
    ):
        np.testing.assert_allclose(data[key], expected, rtol=0, atol=1e-12)
        error = max(error, float(np.max(abs(data[key] - expected))))
    return error
