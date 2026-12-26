"""R5628. Training streams and a separate exact reference for R5629–5631."""

import json
from fractions import Fraction
from itertools import product
from math import comb
from pathlib import Path

import numpy as np

REG = "751c437547462f62d3b2b21f492f93b7aa65711e"
DEST = (
    Path(__file__).resolve().parents[1]
    / "results"
    / "rtm-autoresearch-5628-confirmation-source-stream.json"
)
RAW = DEST.with_suffix(".npz")
SHAPE = (96, 32)
LENGTHS = (8, 12, 24)
SEEDS = (0, 1, 2)
COST = 0.0015
PATHS = np.array(
    [[[0, 0, 0], [1, 1, 1]], [[1, 0, 0], [0, 1, 1]], [[1, 1, 0], [0, 0, 1]]]
)
PRIOR = np.array([[2, 2], [1, 1], [1, 1]]) / 8


def _count_law(probability):
    """Exact Bernoulli convolution for a 16-observation block."""
    pmf = [Fraction(1)]
    for _ in range(16):
        pmf = [
            a * (1 - probability) + b * probability
            for a, b in zip([*pmf, 0], [0, *pmf], strict=True)
        ]
    return pmf


def _mismatch(s):
    votes = [sum(_count_law(p)[12:]) for p in (Fraction(1, 2), Fraction(9, 10))]
    return sum(
        (s if a != b else 1 - s)
        * (votes[a] * (1 - votes[b]) + (1 - votes[a]) * votes[b])
        / 2
        for a, b in product((0, 1), repeat=2)
    )


Q = np.array([float(_mismatch(s)) for s in (Fraction(1, 8), Fraction(1, 5))])


def _draw(rng, shape):
    length = np.asarray(LENGTHS)[rng.integers(3, size=shape)]
    timing = np.array([0, 0, 1, 2])[rng.integers(4, size=shape)]
    current = rng.integers(2, size=shape)
    rates = Q[PATHS[timing, current]]
    counts = rng.binomial(length[..., None], rates, size=(*shape, 3))
    return {
        "train_m": length,
        "train_timing": timing,
        "train_current": current,
        "train_counts": counts,
    }


def training(seed):
    if seed not in SEEDS:
        raise ValueError("Unknown R5628 training seed")
    return _draw(np.random.default_rng(np.random.SeedSequence([5628, seed])), SHAPE)


def posterior(grid):
    """Direct products of binomial probabilities for six chronological paths."""
    if (
        grid.ndim != 2
        or grid.shape[1] != 3
        or grid.dtype.kind not in "iu"
        or not ((0 <= grid) & (grid <= 16)).all()
    ):
        raise ValueError("Expected three held mismatch counts")
    pmf = np.array(
        [[comb(16, k) * q**k * (1 - q) ** (16 - k) for k in range(17)] for q in Q]
    )
    joint = np.empty((len(grid), 3, 2))
    for t, c in product(range(3), range(2)):
        joint[:, t, c] = PRIOR[t, c] * pmf[PATHS[t, c], grid].prod(1)
    mass = joint.sum((1, 2))
    return joint, joint / mass[:, None, None]


def check(p):
    """Value of a single new mismatch indicator, before paying its cost."""
    p = np.asarray(p, float)
    if not ((0 <= p) & (p <= 1)).all():
        raise ValueError("Invalid high-risk probability")
    low, high = Q
    qbar = (1 - p) * low + p * high
    after = np.stack((p * (1 - high) / (1 - qbar), p * high / qbar), axis=-1)
    gain = (p * (1 - p) * (high - low)) ** 2 / (qbar * (1 - qbar))
    bit = np.stack((1 - qbar, qbar), axis=-1)
    np.testing.assert_allclose((bit * after).sum(-1), p, rtol=0, atol=1e-14)
    np.testing.assert_allclose(
        (bit * (after - p[..., None]) ** 2).sum(-1), gain, rtol=0, atol=1e-14
    )
    return {"qbar": qbar, "gain": gain, "probe": gain > COST, "updated": after}


def evaluate(p, joint):
    """Score each policy under the true six-state law, including both new replies."""
    actual = joint.sum(1)
    mass = actual.sum(1)
    rule = check(p)
    probe = rule["probe"]
    base = ((p[:, None] - np.arange(2)) ** 2 * actual).sum(1)
    # Axes are observed grid, true current class and extra reply.
    event = actual[..., None] * np.stack((1 - Q, Q), axis=1)
    after = ((rule["updated"][:, None, :] - np.arange(2)[:, None]) ** 2 * event).sum(
        (1, 2)
    )
    selected = np.where(probe, after, base)
    count = float(mass @ probe)
    return {
        "brier": float(base.sum()),
        "alwaysBrier": float(after.sum()),
        "alwaysWithCost": float(after.sum() + COST),
        "probeMass": count,
        "probeCells": int(probe.sum()),
        "selectedBrier": float(selected.sum()),
        "selectedWithCost": float(selected.sum() + COST * count),
        "randomWithCost": float(
            (1 - count) * base.sum() + count * (after.sum() + COST)
        ),
    }


def reference(grid, joint):
    independent, post = posterior(grid)
    np.testing.assert_allclose(joint, independent, rtol=1e-12, atol=0)
    np.testing.assert_allclose(joint.sum(0), PRIOR, rtol=0, atol=1e-13)
    mass = joint.sum((1, 2))
    current = post[:, :, 1].sum(1)
    timing = post.sum(2)
    low, high = Q
    z = grid * np.log(high / low) + (16 - grid) * np.log((1 - high) / (1 - low))
    arms = {
        "prior": np.full(len(grid), 0.5),
        "recent": 1 / (1 + np.exp(-z[:, -1])),
        "all": 1 / (1 + np.exp(-z.sum(1))),
        "exact": current,
    }
    results = {name: evaluate(p, joint) for name, p in arms.items()}
    rule = check(current)
    floor = mass @ (current * (1 - current))
    best = floor - mass @ np.maximum(rule["gain"] - COST, 0)
    for name, p in arms.items():
        if (
            abs(results[name]["brier"] - floor - mass @ (p - current) ** 2) > 1e-12
            or results[name]["selectedWithCost"] < best - 1e-12
        ):
            raise ArithmeticError("Invalid current-class risk")
    if (
        abs(results["exact"]["selectedWithCost"] - best) > 1e-12
        or abs(results["exact"]["alwaysBrier"] - floor + mass @ rule["gain"]) > 1e-12
    ):
        raise ArithmeticError("Invalid value of the extra observation")
    timing_risk = {}
    for name, when in (
        ("exact", timing),
        ("prior", np.broadcast_to(PRIOR.sum(1), timing.shape)),
    ):
        losses = ((when[:, None] - np.eye(3)) ** 2).sum(-1)
        risk = float((losses * joint.sum(2)).sum())
        if (
            abs(risk - mass @ (1 - (timing**2).sum(1) + ((when - timing) ** 2).sum(1)))
            > 1e-12
        ):
            raise ArithmeticError("Invalid timing risk")
        timing_risk[name] = risk
    bad = grid.copy()
    bad[:, 1] = 16 - bad[:, 1]
    altered = posterior(bad)[1]
    corrected = bad.copy()
    corrected[:, 1] = 16 - corrected[:, 1]
    restored = posterior(corrected)[1]
    np.testing.assert_array_equal(restored, post)
    example = int(np.flatnonzero((grid == [0, 4, 3]).all(1))[0])
    recovery = {
        "grid": grid[example].tolist(),
        "reversed": bad[example].tolist(),
        "high": [float(p[example, :, 1].sum()) for p in (post, altered, restored)],
        "maxChange": float(abs(post - altered).max()),
        "maxRestoreError": float(abs(post - restored).max()),
    }
    return {
        "risk": results,
        "timing": timing_risk,
        "recovery": recovery,
    }, {
        "grid": grid,
        "joint": joint,
        "mass": mass,
        "posterior": post,
        "current": current,
        "timing": timing,
        "q": Q,
        "cost": COST,
        **{name: p for name, p in arms.items() if name != "exact"},
        **rule,
    }


def report():
    import rtm_carry_online_budget_confirmation_source_changepoint as cp

    if len(REG) != 40:
        raise ValueError("Missing registration")
    grid, joint = cp.population()
    np.testing.assert_array_equal(grid, np.array(list(product(range(17), repeat=3))))
    np.testing.assert_array_equal(Q, list(map(cp.ref.probability, cp.ref.RISKS)))
    results, raw = reference(grid, joint)
    np.testing.assert_allclose(
        raw["posterior"],
        cp.posterior(cp.segment(cp.oracle(), grid)),
        rtol=1e-12,
        atol=0,
    )
    streams = [training(i) for i in SEEDS]
    raw.update({k: np.stack([v[k] for v in streams]) for k in streams[0]})
    m = raw["train_m"]
    counts = raw["train_counts"]
    if (
        m.shape != (len(SEEDS), *SHAPE)
        or counts.shape != (*m.shape, 3)
        or not np.isin(m, LENGTHS).all()
        or not ((counts >= 0) & (counts <= m[..., None])).all()
    ):
        raise ValueError("Invalid training stream")
    doc = {
        "run": 5628,
        "registration": REG,
        "lawRegistration": cp.REG,
        "numpy": np.__version__,
        "seeds": SEEDS,
        "trainLengths": LENGTHS,
        "trainShape": m.shape,
        "trainLengthCounts": [(m == length).sum((1, 2)).tolist() for length in LENGTHS],
        "testLength": 16,
        "testRows": len(grid),
        "q": Q.tolist(),
        "cost": COST,
        "axes": {
            "train_m": "seed step trajectory. One length for all three segments.",
            "train_counts": "seed step trajectory segment. Mismatch counts.",
            "train_current": "seed step trajectory. Training label low/high.",
            "train_timing": "seed step trajectory. Training label none/after 1/after 2.",
            "grid": "row segment. Only test input, shared across seeds.",
            "joint": "row timing current. True joint probabilities.",
            "posterior": "row timing current. Conditional on the three counts.",
            "current": "row. Posterior probability of high current risk.",
            "timing": "row timing. Posterior on none/after 1/after 2.",
            "q": "Mismatch probabilities under low and high current risk.",
            "updated": "row extra bit (match, mismatch). Updated high probability.",
            "gain": "Expected binary Brier reduction before paying the cost.",
            "probe": "Strictly positive expected reduction after cost.",
        },
        **results,
    }
    return doc, raw


def save(doc, raw):
    import rtm_carry_online_budget_confirmation_cross_read as io

    doc["raw"] = io.write_arrays(RAW, run=5628, registration=REG, seeds=SEEDS, **raw)
    text = (
        json.dumps(doc, sort_keys=True, allow_nan=False, separators=(",", ":")) + "\n"
    )
    if not DEST.exists():
        with DEST.open("x") as fp:
            fp.write(text)
    if DEST.read_text() != text:
        raise ValueError("R5628 summary differs from the existing archive")
    print(io.sha(DEST), doc["raw"])
    print(doc["risk"], doc["timing"], doc["recovery"])


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Assertions required")
    save(*report())
