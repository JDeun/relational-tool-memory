"""R7697. Exact regime histories and an independent audit interval optimizer."""

from collections import defaultdict
from fractions import Fraction

import numpy as np

_H = tuple(map(Fraction, ("0", ".02", ".125", ".25", ".5", ".75", "1")))
_HALF = Fraction(1, 2)
_AUDIT = Fraction(3, 4)
_TOL = Fraction(1, 10**12)


def _optimal(h, n):
    """Partition n pairs into blocks starting with a double observation."""
    # Relative to a known boundary, propagate both possible regimes.
    same, flipped = Fraction(1), Fraction(0)
    rewards = [_AUDIT]
    for _ in range(1, n):
        same, flipped = same * (1 - h) + flipped * h, flipped * (1 - h) + same * h
        rewards.append((1 + max(same, flipped)) / 2)

    # The shortest tied block re-observes at the earliest tied boundary.
    total = [Fraction(0)]
    blocks = [()]
    for size in range(1, n + 1):
        prefix = Fraction(0)
        alternatives = []
        for length in range(1, size + 1):
            prefix += rewards[length - 1]
            alternatives.append(prefix + total[size - length])
        best = max(alternatives)
        first = next(k for k, v in enumerate(alternatives, 1) if best - v <= _TOL)
        total.append(alternatives[first - 1])
        blocks.append((first, *blocks[size - first]))
    return blocks[n], rewards


def _law(h, n=32):
    if not 0 <= h <= 1 or n <= 0:
        raise ValueError("Invalid switch probability or horizon")
    # For a single check at each time, the second version is known exactly.
    # A wrong regime at the first time spoils both joint recovery and parity.
    # A double check instead gets parity right twice but guesses a version pair
    # at the second time, with success probability one half.
    restore = np.full((n, 7), float(_AUDIT))
    parity = np.ones((n, 7))
    parity[:, 3] = float(_AUDIT)
    # State: original regime, current regime, most recent audit, signed count.
    paths = {(r, r, r, 0): _HALF for r in (0, 1)}
    for t in range(n):
        distance = t % 3
        correct = [Fraction(0) for _ in range(4)]
        future = defaultdict(Fraction)
        for (initial, now, previous, score), mass in paths.items():
            if distance == 0:
                if t:
                    score += 1 if now == previous else -1
                previous = now
            else:
                if distance == 2 or score > 0:
                    learned = now == previous
                elif score < 0:
                    learned = now != previous
                else:
                    learned = _HALF
                known = previous ^ (distance == 1 and h > _HALF)
                correct[0] += mass * learned
                correct[1] += mass * (now == previous)
                correct[2] += mass * (known == now)
            correct[3] += mass * (now == initial)
            if h != 1:
                future[initial, now, previous, score] += mass * (1 - h)
            if h:
                future[initial, 1 - now, previous, score] += mass * h
        if sum(future.values()) != 1:
            raise ArithmeticError("Lost probability in audit histories")
        paths = future
        for j, policy in enumerate((0, 1, 2, 5)):
            if distance or (policy == 5 and t):
                restore[t, policy] = parity[t, policy] = float((1 + correct[j]) / 2)

    blocks, rewards = _optimal(h, n)
    t = 0
    for size in blocks:
        for age in range(size):
            restore[t, 6] = float(rewards[age])
            parity[t, 6] = 1 if not age else restore[t, 6]
            t += 1
    return restore, parity


def _response(vote, parity):
    vote = np.asarray(vote)
    if (
        vote.shape != (2, 4, 1024, 20)
        or vote.dtype.kind != "i"
        or not np.isin(vote, [-1, 0, 1]).all()
    ):
        raise ValueError("Invalid R7689 votes")
    # For each predicted pair its complement is equally plausible. The
    # correct parity makes both alternatives equivalent for the answer.
    credit = np.zeros((2, 2, 20), dtype=np.int64)
    for w, (left, right) in enumerate(np.ndindex(2, 2)):
        for c, (_, lf, rf, swap) in enumerate(np.ndindex(2, 2, 2, 2)):
            prediction = vote[:, w, c::16]
            sign = 1 if (left ^ lf ^ swap) == (right ^ rf) else -1
            credit[1] += (1 + sign * prediction).sum(1)
            credit[0] += (1 - sign * prediction).sum(1)
    wrong, right = credit / (2 * 4 * 1024)
    match = parity.mean(axis=1)[..., None, None]
    return match * right + (1 - match) * wrong


def verify(x, z, y):
    h = np.asarray(z["h"])
    if h.shape != (7,) or h.dtype.kind != "f" or not np.isfinite(h).all():
        raise ValueError("Invalid regime probabilities")
    np.testing.assert_array_equal(h, np.array(_H, dtype=np.float64))
    restore, parity = (np.stack(field) for field in zip(*map(_law, _H), strict=True))
    result = {
        "restore": restore,
        "parity": parity,
        "response": _response(x["vote"], parity),
    }
    for name, value in result.items():
        observed = np.asarray(y[name])
        if (
            observed.shape != value.shape
            or observed.dtype.kind != "f"
            or not np.isfinite(observed).all()
        ):
            raise ValueError(f"Invalid {name} table")
        np.testing.assert_allclose(observed, value, atol=1e-12, rtol=0, err_msg=name)
    return result


def report(*, save=False):
    import rtm_repair_memoboundary_policy as p
    import rtm_repair_memofactor_data as src

    sources = (7689, 7695, 7696)
    files = (src.file(7689, "policy"), p.file(7695, "policy"), p.file(7696, "score"))
    metadata = {
        "run": 7697,
        "registration": p.REG,
        "sources": [p.PINS[n] for n in sources],
        "layout": "Trace rational regime masses, optimize blocks between joint checks, and verify paired recovery, parity and response over every display.",
    }
    result = verify(
        *(p.io.load(f, p.PINS[n]) for f, n in zip(files, sources, strict=True))
    )
    if save:
        p.io.save(p.file(7697, "verify"), metadata, result)
    return metadata, result


if __name__ == "__main__":
    report(save=True)
