"""R7443. Integrate three peer ranks conditional on the focal observations."""

from itertools import product

import numpy as np
import rtm_repair_memorecheck_policy as p
from rtm_repair_apimemo_relation import features

io, PINS, REG = p.io, p.PINS, p.REG
DEST = p.file(7443, "verify")
_ENV = np.array(list(product((1, 4, 7), repeat=2)), dtype=np.int64)
_GROUPS = np.arange(32).reshape(4, 8).T
_BARS = np.array([0.05, 0.01, 0.01])
_MASS = 2 * 20**2  # uniform world and two independent error rates in twentieths
_RANK = 12 * _MASS**3  # tie shares for one through four winners
_EPS = 1e-12


def decisions(d, f):
    """Recover each possible reading using only the two observed response keys."""
    runs = np.asarray(d["runs"])
    votes = np.asarray(f["votes"])
    passed = np.asarray(f["passed"])
    if (
        runs.shape != (32, 3, 3)
        or votes.shape != (2, 32, 2, 2, 17)
        or votes.dtype.kind != "i"
        or not np.isin(votes, (-1, 0, 1)).all()
        or passed.shape != (2,)
        or passed.dtype.kind != "b"
    ):
        raise ValueError("Incorrect R7435/R7438 input layout")

    sim = np.empty((32, 2, 2))
    for i, (past, probe, _) in enumerate(runs):
        a = [features(past[0], value) for value in past[1:]]
        b = [features(probe[0], value) for value in probe[1:]]
        for x, y in np.ndindex(2, 2):
            sim[i, x, y] = np.round(a[x] @ b[y], 12)

    read = np.empty((2, 32, 2, 2, 2, 3), dtype=np.int8)
    for old, probe in np.ndindex(2, 2):
        methods = (4, 1, 15) if old == probe else (10, 11, 16)
        read[..., old, probe, :] = votes[..., probe, :].take(methods, axis=-1)
    return {
        "sim": sim,
        "groups": _GROUPS.copy(),
        "env": _ENV / 20,
        "bars": _BARS.copy(),
        "read": read,
        "ignore": votes.take([7, 9, 14], axis=-1).astype(np.int8),
        "passed": passed.copy(),
    }


def _mass(world, old, probe):
    flips = np.array([old, probe]) != world
    return np.where(flips, _ENV, 20 - _ENV).prod(axis=1)


def _ranks(sim):
    """Conditional selection numerators for low, uniform and high priority."""
    observed = np.stack(
        [_mass(0, a, b) + _mass(1, a, b) for a, b in np.ndindex(2, 2)], axis=1
    )
    scores = sim.reshape(32, 4)
    ranks = np.full((9, 32, 4, 3), _RANK // 4, dtype=np.int64)
    for group in _GROUPS:
        for i in group:
            for state, value in enumerate(scores[i]):
                # Coefficient k counts cases with no strictly better peer and
                # exactly k equal peers. The other peers are strictly worse.
                coeff = np.ones((9, 2, 1), dtype=np.int64)
                for j in group[group != i]:
                    peer = scores[j]
                    worse = observed @ np.stack((peer > value, peer < value), axis=1)
                    equal = observed @ (peer == value)
                    nxt = np.zeros((9, 2, coeff.shape[2] + 1), dtype=np.int64)
                    nxt[..., :-1] += coeff * worse[..., None]
                    nxt[..., 1:] += coeff * equal[:, None, None]
                    coeff = nxt
                ranks[:, i, state, ::2] = coeff @ np.array([12, 6, 4, 3])

    total = (ranks * observed[:, None, :, None])[:, _GROUPS].sum((2, 3))
    if not np.all(total == _RANK * _MASS):
        raise ValueError("The policy must select exactly one item per group")
    return ranks.reshape(9, 32, 2, 2, 3)


def _valid(hit, rate, passed):
    gain = rate[..., 0, 0] - rate[..., 0, 1]
    omitted = np.stack([np.delete(gain, g, axis=1).mean((0, 1)) for g in range(8)])
    return (
        passed
        & ((hit[..., 0] - hit[..., 1]).mean() >= _BARS[0] - _EPS)
        & (gain.mean((0, 1)) >= _BARS[1] - _EPS)
        & (gain.mean(1).min(0) >= -_BARS[2] - _EPS)
        & (omitted.min(0) > _EPS)
    )


def rebuild(z):
    """Sum integer half-points for two languages before normalizing each group."""
    ranks = _ranks(z["sim"])
    read = z["read"].sum(axis=2, dtype=np.int64).swapaxes(0, 1)
    ignore = z["ignore"].sum(axis=2, dtype=np.int64).swapaxes(0, 1)
    hits = np.zeros((9, 32, 3), dtype=np.int64)
    points = np.zeros((9, 32, 2, 3, 5), dtype=np.int64)
    for world, old, probe in np.ndindex(2, 2, 2):
        mass = _mass(world, old, probe)
        checked = ranks[:, :, old, probe] * mass[:, None, None]
        if old != world:
            hits += checked

        sign = 1 - 2 * world
        before = 2 + sign * read[:, :, old, probe]
        after = 2 + sign * read[:, :, world, probe]
        skipped = 2 + sign * ignore[:, :, probe]
        full = _RANK * mass[:, None, None, None]
        points[..., 3] += full * before
        points[..., 4] += full * skipped
        points[..., :3] += checked[:, :, None, None, :] * (after - before)[..., None]

    # The first three columns accumulated only the improvement on the chosen item.
    points[..., :3] += points[..., 3:4]
    denominator = _MASS * _RANK
    hit = hits[:, _GROUPS].sum(2) / denominator
    totals = points[:, _GROUPS].sum(2)
    rate = totals / (16 * denominator)
    half = (totals[..., :3] + totals[..., 3:4]) / (32 * denominator)
    return {
        "hit": hit,
        "rate": rate,
        "half": half,
        "valid": _valid(hit, rate, z["passed"]),
    }


def _check(saved, fresh):
    if saved.keys() != fresh.keys():
        raise ValueError("Unexpected result fields")
    for name, value in fresh.items():
        actual = np.asarray(saved[name])
        if actual.shape != value.shape or actual.dtype.kind != value.dtype.kind:
            raise ValueError(f"Changed shape or type for {name}")
        if value.dtype.kind == "f":
            if not np.isfinite(value).all() or not np.isfinite(actual).all():
                raise ValueError(f"Nonfinite {name}")
            np.testing.assert_allclose(actual, value, atol=_EPS, rtol=0, err_msg=name)
        else:
            np.testing.assert_array_equal(actual, value, err_msg=name)


def report():
    import rtm_repair_memorecheck_score as s

    z = decisions(*p.inputs())
    _check(io.load(p.DEST, PINS[7441]), z)
    y = rebuild(z)
    _check(io.load(s.DEST, PINS[7442]), y)
    return {
        "run": 7443,
        "registration": REG,
        "sources": [PINS[n] for n in (7435, 7438, 7441, 7442)],
        "layout": "Independent integer integration of peer ranks, ties, error hits, rechecks and all primary gates.",
    }, {"hit": y["hit"], "valid": y["valid"]}


if __name__ == "__main__":
    io.save(DEST, *report())
