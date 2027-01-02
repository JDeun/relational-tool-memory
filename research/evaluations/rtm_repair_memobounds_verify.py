"""R7458. Reconstruct recheck endpoints by peer ranks and bisect error limits."""

import numpy as np
import rtm_repair_memobounds_policy as p
import rtm_repair_memorecheck_verify as ranks

io, PINS, REG = p.io, p.PINS, p.REG
DEST = p.file(7458, "verify")
_MIX = np.array([[0, 0], [0.2, 0], [0, 0.5], [0.2, 0.5], [0.1, 0]])
_EPS = 1e-12


def _language(read, ignore, low_sim):
    """Condition on the observed pair before selecting any replacement."""
    changed = ranks._ranks(-abs(read - ignore[:, None, :]))
    share = np.stack(
        (changed[..., 0], changed[..., 1], low_sim, np.zeros_like(low_sim)), axis=-1
    )
    points = np.zeros((3, 9, 32, 4), dtype=np.int64)
    for world, old, probe in np.ndindex(2, 2, 2):
        weight = ranks._mass(world, old, probe)[:, None, None]
        picked = share[:, :, old, probe]
        sign = 1 - 2 * world
        keep = 1 + sign * read[:, old, probe]
        # The last endpoint applies the probe's key to the first input.
        after = np.stack(
            [1 + sign * read[:, key, probe] for key in (world, 1 - world, probe)]
        )
        unselected = (ranks._RANK - picked) * keep[:, None]
        points += weight * (unselected + picked * after[:, None, :, None])
    return points


def decisions(z, y):
    """Rebuild three endpoint tables independently of the four-item enumeration."""
    read, ignore = np.asarray(z["read"]), np.asarray(z["ignore"])
    sim, passed, rate = map(np.asarray, (z["sim"], z["passed"], y["rate"]))
    if (
        read.shape != (2, 32, 2, 2, 2, 2)
        or ignore.shape != (2, 32, 2, 2, 2)
        or any(
            x.dtype.kind != "i" or not np.isin(x, (-1, 0, 1)).all()
            for x in (read, ignore)
        )
        or sim.shape != (32, 2, 2)
        or not np.isfinite(sim).all()
        or passed.shape != (2,)
        or passed.dtype.kind != "b"
        or not np.array_equal(z["groups"], ranks._GROUPS)
        or not np.array_equal(z["env"], ranks._ENV / 20)
        or rate.shape != (9, 8, 2, 2, 6)
        or rate.dtype.kind != "f"
        or not np.isfinite(rate).all()
    ):
        raise ValueError("Invalid R7453 or R7454 table")
    low_sim = ranks._ranks(sim)[..., 0]
    totals = np.zeros((3, 9, 32, 2, 2, 4), dtype=np.int64)
    for model, method, lang in np.ndindex(2, 2, 2):
        totals[:, :, :, model, method] += _language(
            read[model, :, lang, :, :, method],
            ignore[model, :, lang, :, method],
            low_sim,
        )
    # Four items, two separately allocated languages, two half-points per answer.
    endpoint = totals[:, :, ranks._GROUPS].sum(3) / (16 * ranks._MASS * ranks._RANK)
    board = rate.take([0, 1, 2, 4], axis=-1)
    np.testing.assert_allclose(endpoint[0], board, rtol=0, atol=_EPS)
    return {
        "board": board,
        "endpoint": endpoint,
        "mix": _MIX.copy(),
        "passed": passed.copy(),
    }


def _limit(start, end):
    """Find the right edge of the feasible interval containing zero error."""
    start, end = np.atleast_1d(start), np.atleast_1d(end)
    if start.min() < -_EPS:
        return -1.0
    crossing = (end < 0) & (end < start - _EPS)
    if not crossing.any():
        return 1.0
    start, end = start[crossing], end[crossing]
    low, high = 0.0, 1.0
    for _ in range(60):
        trial = (low + high) / 2
        if ((1 - trial) * start + trial * end).min() >= 0:
            low = trial
        else:
            high = trial
    return low


def _bounds(endpoint):
    contrasts = endpoint[:2, ..., 0] - endpoint[:2, ..., 3]
    gain = contrasts.mean(axis=2)
    bound = np.empty((2, 2, 2))
    for model, method in np.ndindex(2, 2):
        a, b = gain[:, :, model, method]
        bound[model, method] = _limit(a, b), _limit(a.mean(), b.mean())
    return bound


def rebuild(u):
    """Use the four corners only for guarantees. The fifth mixture is diagnostic."""
    truth, opposite, probe = u["endpoint"]
    rate = np.stack(
        [(1 - c) * ((1 - e) * truth + e * opposite) + c * probe for e, c in _MIX]
    )
    gains = rate[:4, ..., :1] - rate[:4, ..., 1:]
    mean = gains.mean((1, 2)).min(0)
    worst = gains.mean(2).min((0, 1))
    omitted = np.stack(
        [np.delete(gains, group, axis=2).mean((1, 2)) for group in range(8)]
    ).min((0, 1))
    valid = (
        u["passed"][:, None, None]
        & (mean >= 0.01 - _EPS)
        & (worst >= -0.01 - _EPS)
        & (omitted > _EPS)
    )
    return {
        "rate": rate,
        "mean": mean,
        "worst": worst,
        "omit": omitted,
        "bound": _bounds(u["endpoint"]),
        "valid": valid,
    }


def report():
    import rtm_repair_memobounds_score as s

    u = decisions(*p.inputs())
    ranks._check(io.load(p.DEST, PINS[7456]), u)
    y = rebuild(u)
    ranks._check(io.load(s.DEST, PINS[7457]), y)
    return {
        "run": 7458,
        "registration": REG,
        "sources": [PINS[n] for n in (7453, 7454, 7456, 7457)],
        "layout": "Condition on observed keys, integrate the three peer ranks in integer half-points, then bisect feasible no-copy error rates. Check all endpoint and score arrays.",
    }, {"bound": y["bound"], "valid": y["valid"]}


if __name__ == "__main__":
    io.save(DEST, *report())
