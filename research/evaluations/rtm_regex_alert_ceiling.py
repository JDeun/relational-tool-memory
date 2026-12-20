"""R5799. Exact summation of attainable expected improvement for one alert."""

from itertools import product
from math import factorial, prod

import numpy as np
import rtm_regex_alert as task

REG = "b98dbd1d05a4cc52756780cf2f98adc3ec7a7c25"
DEST = task.DEST.with_name("rtm-autoresearch-5799-regex-alert-ceiling.json")
DEV = ((1.0, 0, 0.5), (1.0, 6, 0.5))
HELD = tuple(
    (a, k, w) for a in (0.35, 2.0) for k, w in ((0, 0.25), (4, 0.125), (8, 0.125))
)
LENGTHS = (4, 2, 2, 4)


def blocks():
    def options(n):
        return [(i, j, n - i - j) for i in range(n + 1) for j in range(n + 1 - i)]

    counts = np.array(list(product(*(options(n) for n in LENGTHS))), dtype=np.int64)
    top = prod(factorial(n) for n in LENGTHS)
    multiplicity = top // np.array([factorial(n) for n in range(5)])[counts].prod(
        (1, 2)
    )
    assert len(counts) == 8100 and multiplicity.sum() == 3**12
    return counts, multiplicity


def integrated(c, alpha):
    # Per ordered sequence, before multiplying by blockwise multiplicities.
    def rising(x):
        return np.r_[1.0, np.cumprod(x + np.arange(12))]

    return rising(alpha)[c].prod(1) / rising(3 * alpha)[c.sum(1)]


def prior_predictive(counts, mixture):
    edges = np.r_[0, np.cumsum(LENGTHS)].tolist()
    joint = np.zeros((len(counts), 3))
    for alpha, k, weight in mixture:
        j = edges.index(k)
        a, b = counts[:, :j].sum(1), counts[:, j:].sum(1)
        evidence = integrated(a, alpha) * integrated(b, alpha)
        joint += weight * evidence[:, None] * (b + alpha) / (12 - k + 3 * alpha)
    mass = joint.sum(1)
    return mass, joint / mass[:, None]


def risk(actual, forecast):
    """Integrate both binary squared errors and the inspection price by cause."""
    rows = []
    for j in range(3):
        score = np.full(len(actual), task.FEE * int(j != 0))
        for y, truth in enumerate(task.PAIRS):
            keep = (task.PAIRS[:, j - 1] == truth[j - 1]) if j else np.ones(3, bool)
            p = forecast * keep
            prediction = (p @ task.PAIRS) / p.sum(1, keepdims=True)
            score += actual[:, y] * ((prediction - truth) ** 2).mean(1)
        rows.append(score)
    return np.stack(rows, axis=-1)


def report():
    counts, multiplicity = blocks()
    histories = {}
    for key, mix in (("development", DEV), ("held", HELD)):
        m, p = prior_predictive(counts, mix)
        mass = m * multiplicity
        np.testing.assert_allclose(mass.sum(), 1.0, atol=1e-13, rtol=0)
        np.testing.assert_allclose(mass @ p, 1 / 3, atol=1e-13, rtol=0)
        histories[key] = (mass, p)
    mass, p = histories["held"]
    q = histories["development"][1]
    # Confirm that the comparator uses exactly the priors of the locked policy.
    representative = np.stack(
        [
            np.concatenate([np.repeat(np.arange(3), block) for block in row])
            for row in counts
        ]
    )
    np.testing.assert_allclose(q, task.prior(representative), rtol=0, atol=1e-13)
    action = task.choose(q)
    best = task.choose(p)
    true_risk = risk(p, p)
    dev_risk = risk(q, q)
    ix = np.arange(len(mass))
    np.testing.assert_allclose(
        dev_risk[ix, action], dev_risk.min(1), atol=1e-13, rtol=0
    )
    np.testing.assert_allclose(
        true_risk[ix, best], true_risk.min(1), atol=1e-13, rtol=0
    )
    baseline = risk(p, q)[ix, action]
    fixed = true_risk[ix, action]
    optimal = true_risk.min(1)
    regret = np.column_stack([fixed - optimal, baseline - fixed])
    if np.min(regret) < -1e-12:
        raise ArithmeticError("Negative expected regret")
    gap = mass @ regret
    np.testing.assert_allclose(
        gap.sum(), mass @ (baseline - optimal), rtol=0, atol=1e-13
    )
    return (
        {
            "run": 5799,
            "registration": REG,
            "development": DEV,
            "held": HELD,
            "blocks": LENGTHS,
            "rows": len(counts),
            "ordered": int(multiplicity.sum()),
            "total": float(mass.sum()),
            "direct": float(mass @ baseline),
            "optimal": float(mass @ optimal),
            "choiceGap": float(gap[0]),
            "forecastGap": float(gap[1]),
            "gap": float(gap.sum()),
            "axes": "counts=block class,block,cause; regret=block class,[choice,conditional forecast]; action and best refer to development-law and held-law choices",
        },
        {
            "counts": counts,
            "multiplicity": multiplicity,
            "mass": mass,
            "trainingPrediction": q,
            "prediction": p,
            "action": action,
            "best": best,
            "baseline": baseline,
            "optimal": optimal,
            "regret": regret,
        },
    )


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Assertions required")
    task.save(DEST, *report())
