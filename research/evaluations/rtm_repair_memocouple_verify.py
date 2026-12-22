"""R7502. Enumerate all audit outcomes and bound gains with integer masses."""

from itertools import product

import numpy as np

_RATES = ((1, 7), (2, 5), (4, 4), (5, 2), (7, 1))
_VERTICES = tuple(product((0, 1), repeat=4))
_AUDITS = tuple(product(range(4), repeat=4))


def _joint(a, b, c):
    """Integer mass in order 00, 01, 10, 11, with 20 units per tool."""
    return 20 - a - b + c, b - c, a - c, c


def _allocation(a, b):
    """Sum 256 distinct four-tool outcomes at each of the 16 vertices."""
    weights = np.zeros((16, 2, 3), np.int64)
    laws = (_joint(a, b, 0), _joint(a, b, min(a, b)))
    for i, vertex in enumerate(_VERTICES):
        for flags in _AUDITS:
            mass = 1
            for side, flag in zip(vertex, flags, strict=True):
                mass *= laws[side][flag]
            # Outcome 01 is evidence for past, outcome 10 for the check.
            advantage = flags.count(1) - flags.count(2)
            for j, threshold in enumerate((2, 1)):
                action = (
                    1 if advantage >= threshold else 2 if advantage <= -threshold else 0
                )
                weights[i, j, action] += mass
    if not (weights.sum(-1) == 20**4).all():
        raise ArithmeticError("Incomplete audit mass")
    return weights


def _points(votes):
    if (
        votes.shape != (3, 32, 2, 2, 2, 2, 2, 2, 2, 3)
        or votes.dtype.kind != "i"
        or not np.isin(votes, (-1, 0, 1)).all()
    ):
        raise ValueError("Invalid signed responses")
    if not np.array_equal(votes[..., 0, :, :, :], votes[..., 1, ::-1, ::-1, :]):
        raise ValueError("Different decisions for identical observations")
    earned = np.zeros((3, 32, 2, 2, 3), dtype=np.int64)
    for lang, alias, slip, world in np.ndindex(2, 2, 2, 2):
        vote = votes[:, :, lang, alias, alias, slip, world]
        earned += 1 + (1 - 2 * world) * vote
    points = earned.reshape(3, 32, 4, 3)
    # Under equal worlds, inverting both errors complements each action's credit.
    if not (points + points[:, :, ::-1] == 32).all():
        raise ArithmeticError("Target dependence did not cancel")
    return points


def _limits(by_fold):
    """Compare a common four-slot vertex with independently variable fold vertices."""
    pooled = by_fold.sum(axis=3)
    shared = []
    free = []
    for reduce in (np.min, np.max):
        shared.append(reduce(pooled, axis=-2).sum(2))
        free.append(reduce(by_fold, axis=-2).sum((2, 3)))
    return np.stack(shared, axis=-1), np.stack(free, axis=-1)


def recount(votes):
    points = _points(votes)
    weights = np.stack([_allocation(a, b) for a, b in _RATES])
    fixed = np.zeros((3, 2, 3), dtype=np.int64)
    by_fold = np.empty((3, 2, 5, 8, 16, 2), dtype=np.int64)
    for env, (a, b) in enumerate(_RATES):
        for shift, (p, q) in enumerate(((a, b), (b, a))):
            # Target c cancels before excluding audited items. Choose c=0.
            utility = np.einsum("riaj,a->rij", points, _joint(p, q, 0))
            for group in range(8):
                retained = utility[:, np.arange(32) % 8 != group].sum(1)
                fixed[:, shift] += retained
                delta = retained - retained[:, :1]
                by_fold[:, shift, env, group] = np.einsum(
                    "va,ika->vik", delta, weights[env]
                )
    np.testing.assert_array_equal(fixed[:, 0], fixed[:, 1])
    pooled, free = _limits(by_fold)
    # 28 targets, 16 requests, two half-points each and five joint draws.
    unit = 28 * 16 * 2 * 20**5
    denominator = 8 * 5 * unit
    baseline = fixed[:, 0] * 20**4
    floor = free[:, 0, 0, 0]
    return {
        "allocation": weights / 20**4,
        "gain": by_fold.sum(3) / (8 * unit),
        "bounds": pooled / denominator,
        "freeBounds": free / denominator,
        "fixed": baseline / denominator,
        "valid": (100 * floor >= denominator)
        & (baseline[:, 0] + floor > baseline[:, 1:].max(1)),
        "negative": free[:, 1, 0, 1] < 0,
    }


def verify(votes, z, s):
    """Compare both frozen policy fields and all transfer statistics."""
    np.testing.assert_array_equal(votes, z["votes"])
    rebuilt = recount(votes)
    for name, value in rebuilt.items():
        actual = np.asarray((z if name == "allocation" else s)[name])
        if actual.shape != value.shape or not np.isfinite(actual).all():
            raise ValueError(f"Malformed {name}")
        if value.dtype.kind == "b":
            np.testing.assert_array_equal(actual, value, strict=True)
        else:
            np.testing.assert_allclose(actual, value, rtol=0, atol=1e-12)
    return rebuilt


def report():
    import rtm_repair_memocouple_policy as p

    votes = p.io.load(p.prior.DEST, p.PINS[7494])["votes"]
    z = p.io.load(p.file(7500, "policy"), p.PINS[7500])
    s = p.io.load(p.file(7501, "score"), p.PINS[7501])
    return {
        "run": 7502,
        "registration": p.REG,
        "sources": [p.PINS[n] for n in (7494, 7500, 7501)],
        "layout": "Exact 256-outcome audits at all 16 vertices. Verify target cancellation, pooled and freely varying fold bounds, fixed readers and free-bound gates.",
    }, verify(votes, z, s)


if __name__ == "__main__":
    import rtm_repair_memocouple_policy as policy

    policy.io.save(policy.file(7502, "verify"), *report())
