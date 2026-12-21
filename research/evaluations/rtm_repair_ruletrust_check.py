"""R7350. Reconstruct directed probe matches and peer decisions using integer odds."""

from itertools import product

import numpy as np
from rtm_repair_ruleprobe_verify_programs import _SIGNS, _pairs, _programs


def _direction(pairs, values, observed):
    signs = {side for i, j, side in pairs if (values[i], values[j]) == tuple(observed)}
    return _SIGNS.index(signs.pop()) if len(signs) == 1 else None


def _classify(data):
    category = np.full((16, 4, 2), 3, np.int8)
    aligned = np.empty_like(category)
    for slot in range(16):
        pairs = _pairs(data["historyExample"][4 * slot : 4 * slot + 4])
        choice = data["chosen"][slot, 2]
        if choice not in range(4):
            raise ValueError("Invalid active probe")
        values = _programs(data["probes"][slot, choice])
        observed = data["observed"][slot, 2]
        for bit in (0, 1):
            decision = _direction(pairs, values, observed[::-1] if bit else observed)
            for initial, signs in enumerate(_SIGNS):
                aligned[slot, initial, bit] = initial if decision is None else decision
                if decision is not None:
                    mismatch = sum(
                        a != b for a, b in zip(signs, _SIGNS[decision], strict=True)
                    )
                    category[slot, initial, bit] = (0, 2, 1)[mismatch]
    return category, aligned


def _flip(agree, both, split):
    """Compare exact joint masses, retaining a 1e-12 posterior tolerance."""
    mass = gap = 0
    for a, b in product((5, 10, 14, 19), (1, 4, 7)):
        # p=a/20, e=b/20, w=(20-a)/60. All four rates have denominator
        # 1200. The common multinomial coefficient cancels between worlds.
        true = 3 * a * (20 - b) + (20 - a) * b
        probe_error = 3 * a * b
        history_error = (20 - a) * (20 - b)
        mismatch = probe_error + history_error
        single = 40 * (20 - a)
        weight = true**agree * mismatch**both * single**split
        mass += weight
        gap += weight * (history_error - probe_error)
    return gap * 10**12 > 1200 * mass


def verify(d, f):
    """Check supported histories and every possible histogram of the remaining slots."""
    for key, shape in (
        ("category", (16, 4, 2)),
        ("aligned", (16, 4, 2)),
        ("bins", (136, 2)),
        ("state", (16, 4, 2, 136, 4)),
    ):
        if f[key].shape != shape or f[key].dtype.kind not in "iu":
            raise ValueError(f"Invalid {key}")
    bins = [tuple(map(int, row)) for row in f["bins"]]
    if set(bins) != {(b, s) for b in range(16) for s in range(16 - b)}:
        raise ValueError("Expected all possible peer count pairs")

    category, aligned = _classify(d)
    np.testing.assert_array_equal(f["category"], category)
    np.testing.assert_array_equal(f["aligned"], aligned)
    valid = category[:, 0, 0] != 3
    np.testing.assert_array_equal(
        category != 3, np.broadcast_to(valid[:, None, None], category.shape)
    )
    initial = np.arange(4)[:, None, None]
    available = int(valid.sum()) - valid.astype(int)
    for count in np.unique(available):
        n = int(count)
        indices = [i for i, (b, s) in enumerate(bins) if b + s <= n]
        flips = np.array(
            [_flip(n - b - s, b, s) for b, s in (bins[i] for i in indices)]
        )
        for slot in np.flatnonzero(available == n):
            actual = f["state"][slot][:, :, indices]
            update = aligned[slot, ..., None]
            code = category[slot, ..., None]
            adaptive = (code == 2) | ((code == 1) & flips)
            # With p=.70 and e=.20, w*(1-e)=.08 is below p*e=.14.
            expected = np.stack(
                np.broadcast_arrays(
                    np.where(adaptive, update, initial),
                    np.where(code == 2, update, initial),
                    update,
                    initial,
                ),
                axis=-1,
            )
            np.testing.assert_array_equal(actual, expected)
