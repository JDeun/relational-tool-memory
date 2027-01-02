"""R7353. Independent exact risk calculation for the peer correction thresholds."""

from itertools import product

import numpy as np

_SCALE = 10**12
_DEN = 1200


def _laws():
    """Joint observation and gain numerators, over a common denominator of 1200."""
    rates, gains = [], []
    for p, e in product((5, 10, 14, 19), (1, 4, 7)):
        # p and e are in twentieths. Compute the mass of every probe outcome
        # and record which error caused the two disagreements.
        probe, archive = 3 * p * e, (20 - p) * (20 - e)
        both, split = probe + archive, 40 * (20 - p)
        rates.append((_DEN - both - split, both, split))
        gains.append(archive - probe)
    return rates, gains


def _choose(table, benefit, n):
    last = {}
    for key, counts in table.items():
        mass = sum(counts) * _DEN
        total = sum(c * g for c, g in zip(counts, benefit, strict=True))
        # Largest integer t with total/mass > t/1000 + 1e-12. Subtracting
        # one integer unit converts the strict inequality to a floor.
        last[key] = (total * _SCALE - mass - 1) // (mass * (_SCALE // 1000))

    denom = _DEN ** (n + 1)
    feasible = {}
    for t in range(251):
        edited = [counts for key, counts in table.items() if last[key] >= t]
        gain = [g * sum(row[i] for row in edited) for i, g in enumerate(benefit)]
        if min(gain) * _SCALE >= -(_SCALE // 200 + 1) * denom:
            feasible[t] = gain
    best = max(map(sum, feasible.values()))
    chosen = max(
        t
        for t, gain in feasible.items()
        if (best - sum(gain)) * _SCALE <= len(benefit) * denom
    )
    return (
        chosen / 1000,
        [value / denom for value in feasible[chosen]],
        {key: limit >= chosen for key, limit in last.items()},
    )


def _thresholds():
    rates, gains = _laws()
    table = {(0, 0): [1] * len(rates)}
    for n in range(16):
        yield _choose(table, gains, n)
        if n == 15:
            break
        # Extend the distribution with one peer. Each value at depth n
        # has denominator 1200**n, shared by every environment.
        updated = {}
        for (b, s), counts in table.items():
            for j, key in enumerate(((b, s), (b + 1, s), (b, s + 1))):
                dest = updated.setdefault(key, [0] * len(rates))
                for i, count in enumerate(counts):
                    dest[i] += count * rates[i][j]
        table = updated


def verify(f, prev):
    """Check the full grid, gain vectors and five actions on all valid bins."""
    if f["threshold"].shape != (16,) or f["gain"].shape != (16, 12):
        raise ValueError("Invalid risk grid dimensions")
    threshold, gain, rules = zip(*_thresholds(), strict=True)
    np.testing.assert_allclose(f["threshold"], threshold, rtol=0, atol=1e-12)
    np.testing.assert_allclose(f["gain"], gain, rtol=0, atol=1e-12)
    bins = np.asarray(prev["bins"])
    cat, align = prev["category"], prev["aligned"]
    if (
        bins.shape != (136, 2)
        or bins.dtype.kind not in "iu"
        or set(map(tuple, bins)) != set(rules[15])
        or cat.shape != (16, 4, 2)
        or align.shape != cat.shape
        or not np.isin(cat, range(4)).all()
        or not np.isin(align, range(4)).all()
        or prev["state"].shape != (16, 4, 2, 136, 4)
        or f["state"].shape != (16, 4, 2, 136, 5)
        or f["state"].dtype.kind not in "iu"
    ):
        raise ValueError("Invalid peer counts or policy layout")
    valid = cat[:, 0, 0] != 3
    np.testing.assert_array_equal(
        cat != 3, np.broadcast_to(valid[:, None, None], cat.shape)
    )
    for slot in range(16):
        rule = rules[np.delete(valid, slot).sum()]
        idx = [i for i, row in enumerate(bins) if tuple(row) in rule]
        flip = np.array([rule[tuple(bins[i])] for i in idx])
        code = cat[slot, ..., None]
        update = (code == 2) | ((code == 1) & flip)
        expected = np.where(update, align[slot, ..., None], np.arange(4)[:, None, None])
        actual = f["state"][slot][:, :, idx]
        np.testing.assert_array_equal(actual[..., :4], prev["state"][slot][:, :, idx])
        np.testing.assert_array_equal(actual[..., 4], expected)
