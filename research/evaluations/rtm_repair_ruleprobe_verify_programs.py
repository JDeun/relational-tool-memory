"""R7344. Reconstruct finite-program evidence and probe selection with integer masses."""

from collections import Counter
from itertools import permutations, product

import numpy as np

_SIGNS = ((1, 1), (-1, -1), (-1, 1), (1, -1))


def _programs(x):
    rows = tuple(tuple(map(int, line.split())) for line in x.split("|"))
    if len(rows) != 3 or any(len(row) != 3 for row in rows):
        raise ValueError("Expected a three by three matrix")
    cells = {value for row in rows for value in row}
    if len(cells) != 9 or min(cells) < 10 or max(cells) > 99:
        raise ValueError("Expected nine distinct two-digit inputs")

    def summaries(row):
        low, middle, high = sorted(row)
        a, b, c = row
        total = a + b + c
        return (
            low,
            high,
            a,
            b,
            c,
            middle,
            total,
            high - low,
            abs(a - c),
            (total + 1) // 3,
        )

    results = []
    for lines in (rows, zip(*rows, strict=True)):
        for vector in zip(*map(summaries, lines), strict=True):
            # Keep distinct programs even if this particular input has ties.
            results.extend(
                f"{a:03d} {b:03d} {c:03d}" for a, b, c in permutations(vector)
            )
    return tuple(results)


def _pairs(history):
    # Enumerate assignments of the two observed outcomes, then match each
    # program on both inputs simultaneously. No true program IDs are used.
    if (
        not np.array_equal(history[:2, 0], history[2:, 0])
        or history[0, 0] == history[1, 0]
        or (history[:2, 1] == history[2:, 1]).any()
    ):
        raise ValueError("Expected two distinct histories, each with two outcomes")
    candidates = {}
    for i, vector in enumerate(zip(*map(_programs, history[:2, 0]), strict=True)):
        candidates.setdefault(vector, []).append(i)
    pairs = []
    for signs in _SIGNS:
        a = tuple(history[k + 2 * (sign < 0), 1] for k, sign in enumerate(signs))
        b = tuple(history[k + 2 * (sign > 0), 1] for k, sign in enumerate(signs))
        for left, right in product(candidates.get(a, ()), candidates.get(b, ())):
            pairs.append((left, right, signs))
    if not pairs:
        raise ValueError("No ordered programs explain the observed histories")
    return pairs


def _design(probes, pairs):
    outcomes, collisions = [], []
    for x in probes:
        values = _programs(x)
        ordered = [(values[i], values[j]) for i, j, _ in pairs]
        bins = Counter(tuple(sorted(z)) for z in ordered)
        collisions.append(sum(n * n for n in bins.values()))
        outcomes.append(ordered)
    return outcomes, collisions


def _scores(pairs, outcomes, chosen, observed, examples):
    # Omit the common factors of 1/10 and 1/5. In particular a tied probe
    # outcome collects both its unchanged mass and its reversed mass.
    weights = np.empty((7, 4, len(pairs)), np.int64)
    for k, (_, _, signs) in enumerate(pairs):
        weights[0, :, k] = [7 if signs == s else 1 for s in _SIGNS]
        for j, probe in enumerate(chosen):
            pair = outcomes[probe][k]
            exact = pair == tuple(observed[j])
            swapped = pair[::-1] == tuple(observed[j])
            weights[1 + j, :, k] = weights[0, :, k] * (4 * exact + swapped)
            weights[4 + j, :, k] = weights[0, :, k] * (exact + 4 * swapped)
    scores = np.zeros((7, 4, len(examples)))
    for t, (x, y) in enumerate(examples):
        values = _programs(x)
        left = [values[i] == y for i, _, _ in pairs]
        right = [values[j] == y for _, j, _ in pairs]
        a, b = weights @ left, weights @ right
        np.divide(a - b, a + b, where=a + b > 0, out=scores[..., t])
    return scores


def verify(data):
    """Check all decisions using the two routing columns only, returning max error."""
    from rtm_repair_ruleprobe_tools import execute

    route = np.asarray(data["index"])[:, :2]
    if (
        route.shape != (128, 2)
        or route.dtype.kind not in "iu"
        or not np.isin(route[:, 0], range(8)).all()
        or not np.isin(route[:, 1], (0, 1)).all()
    ):
        raise ValueError("Invalid request routing")
    slots = 2 * route[:, 0] + route[:, 1]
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
    ):
        if data[key].shape != shape:
            raise ValueError(f"Invalid shape for {key}")
    random = np.random.default_rng(733904).integers(4, size=16)
    scores = np.empty((7, 4, 128))
    for slot in range(16):
        pairs = _pairs(data["historyExample"][4 * slot : 4 * slot + 4])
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
        scores[:, :, current] = _scores(
            pairs, outcomes, chosen, observed, data["example"][current]
        )
    np.testing.assert_allclose(data["score"], scores, rtol=0, atol=1e-12)
    return float(np.max(abs(data["score"] - scores)))
