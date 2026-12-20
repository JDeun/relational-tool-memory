"""R5899. Observationally equivalent change mechanisms and exact intervention likelihoods."""

from itertools import product

import numpy as np
import rtm_prefix_locks as locks
import rtm_priority_observe as prior

REG = "afe6d84964f746dd638980e7b90c1351559b2966"
io = prior.io
DEST = prior.ext.base.data.prior.file(5899, "sharing")
# Two alternative regimes indexed by their probability of changing the code table.
FLIP = np.array([0.05, 0.45])
ORDER = FLIP[::-1]
ALERT = FLIP * (1 - ORDER) + ORDER * (1 - FLIP)
RISK = FLIP * (1 - ORDER) / ALERT
QUIET = FLIP * ORDER / (1 - ALERT)
RATES = np.array([0.0, 0.5, 1.0])
RULES = ("local", "common", "adaptive")


def infer(bits):
    bits = np.asarray(bits)
    if (
        bits.ndim != 1
        or len(bits) > 3
        or bits.dtype.kind not in "ibuf"
        or not np.isin(bits, [0, 1]).all()
    ):
        raise ValueError("Expected up to three observed intervention responses")
    n = int(bits.sum())
    like = RISK**n * (1 - RISK) ** (len(bits) - n)
    mass = np.array([0.5 ** len(bits), like.mean()])
    common = mass[1] / mass.sum()
    regime = like[1] / like.sum()
    shared = (1 - regime) * RISK[0] + regime * RISK[1]
    return {
        "mass": mass,
        "common": common,
        "regime": regime,
        "risk": np.array([0.5, shared, 0.5 + common * (shared - 0.5)]),
    }


def select(power, grid, cap):
    if (
        power.shape != (12,)
        or not np.isfinite(power).all()
        or (power < 0).any()
        or grid.shape != (4096, 12)
        or not np.isin(grid, [0, 1]).all()
        or isinstance(cap, (bool, np.bool_))
        or not isinstance(cap, (int, np.integer))
        or not 0 <= cap <= 3
    ):
        raise ValueError(
            "Expected alert patterns, twelve nonnegative powers and cap 0..3"
        )
    ranked = np.where(grid == 1, power, -1.0)
    idx = np.argsort(-ranked, axis=1, kind="stable")[:, :cap]
    result = np.zeros_like(grid, bool)
    np.put_along_axis(result, idx, True, axis=1)
    return result & (grid == 1)


def report():
    source = locks.PINS[5895]
    v = io.load(prior.DEST, source)
    table = v["observed"][0, :, :, 0]
    np.testing.assert_array_equal(
        v["observed"], np.broadcast_to(table[:, :, None], (2, 2, 2, 12))
    )
    joint = np.stack(
        [np.outer([1 - s, s], [1 - f, f]) for s, f in zip(ORDER, FLIP, strict=True)]
    )
    np.testing.assert_allclose(joint[:, table == 1].sum(-1), ALERT, atol=1e-14, rtol=0)
    np.testing.assert_allclose(ALERT, 0.455, atol=1e-14, rtol=0)
    np.testing.assert_allclose(QUIET, QUIET[0], atol=1e-14, rtol=0)
    np.testing.assert_allclose(RISK.mean(), 0.5, atol=1e-14, rtol=0)
    grid = v["grid"]
    weight = np.where(grid, ALERT[0], 1 - ALERT[0]).prod(-1)
    np.testing.assert_allclose(weight.sum(), 1, atol=1e-13, rtol=0)
    rows = []
    codes = []
    for n in range(4):
        start = len(rows)
        for bits in product((0, 1), repeat=n):
            row = infer(bits)
            if n <= 1:
                np.testing.assert_allclose(row["common"], 0.5)
            # With one record removed, arrive at the same posterior as replaying
            # the surviving evidence. Re-inserting it may change the order.
            if n:
                for j in range(n):
                    reduced = bits[:j] + bits[j + 1 :]
                    with_last = reduced + (bits[j],)
                    for k, x in row.items():
                        np.testing.assert_array_equal(infer(with_last)[k], x)
                    remaining = infer(reduced)
                    alternatives = [infer(reduced + (b,)) for b in (0, 1)]
                    marginal = sum(a["mass"] for a in alternatives)
                    np.testing.assert_allclose(
                        remaining["mass"], marginal, atol=1e-14, rtol=0
                    )
            rows.append(row)
            codes.append(bits + (2,) * (3 - n))
        np.testing.assert_allclose(
            sum(r["mass"] for r in rows[start:]), 1, atol=1e-14, rtol=0
        )
    return {
        "registration": REG,
        "run": 5899,
        "source": source,
        "rules": RULES,
        "axes": "joint: regime,order,flip. bits: ordered isolated replies, 2 for padding. mass: ordered reply likelihoods in independent and common regimes.",
    }, {
        "grid": grid,
        "weight": weight,
        "bits": np.asarray(codes, np.uint8),
        "joint": joint,
        "alert": ALERT,
        "quiet": QUIET,
        "conflict": RISK,
        "rates": RATES,
        **{k: np.stack([v[k] for v in rows]) for k in rows[0]},
    }


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Assertions required")
    io.save(DEST, *report())
