"""R7664. Exact residual-error check for partial verification of two tools."""

from fractions import Fraction as F

import numpy as np
from rtm_repair_apimemo_verify import _check

_FLIP = (F(0), F(1, 10), F(1, 4), F(1, 2), F(3, 4), F(1))


def decisions():
    k = np.arange(-4, 5)
    # Smaller rank is checked. All agreements have the same rank,
    # strictly after the largest possible magnitude of a disagreement.
    rank = np.column_stack((np.full(9, 5), abs(k)))
    order = rank[:, None, :, None] - rank[None, :, None, :]
    return {"repeatChoice": (1 + np.sign(k)) / 2, "checkLeft": (1 - np.sign(order)) / 2}


def _histogram():
    # Condition on repeat being better historically. Interchanging O
    # and R reverses k without changing the magnitude or selected error.
    counts = [1]
    for _ in range(4):
        counts = np.convolve(counts, [8, 61, 31]).tolist()
    if sum(counts) != 100**4:
        raise ArithmeticError("Invalid audit mass")
    return tuple(F(n, 100**4) for n in counts)


def _residual(rho):
    p = _histogram()
    good, bad = F(8, 100), F(31, 100)
    mismatch = good + bad
    left_error = (1 - rho) * bad + rho * good
    right_error = (1 - rho) * good + rho * bad
    # Per absolute k, retain the joint probability of disagreement
    # and an incorrect provisional record, before the trusted call.
    mass = [p[4]]
    wrong = [p[4] * mismatch / 2]
    for j in range(1, 5):
        mass.append(p[4 - j] + p[4 + j])
        wrong.append(p[4 - j] * left_error + p[4 + j] * right_error)
    # With two disagreements, the unverified tool has larger |k|.
    # Either ordering contributes for unequal ranks, and ties count once.
    factors = [2 * sum(mass[:j]) + m for j, m in enumerate(mass)]
    if sum(m * f for m, f in zip(mass, factors, strict=True)) != 1:
        raise ArithmeticError("Invalid order statistic")
    ranked = sum(w * f for w, f in zip(wrong, factors, strict=True))
    # With zero or one disagreement, mismatch-priority always leaves
    # one agreeing record, wrong with conditional probability 4/61.
    same_wrong = F(4, 100)
    background = same_wrong * (1 + mismatch)
    fixed = background + mismatch**2 / 2
    return (
        background + mismatch * ranked,
        same_wrong + sum(wrong),
        background + mismatch * sum(wrong),
        fixed,
        fixed,
        fixed,
        background + mismatch * good,
    )


def recount(x):
    votes = np.asarray(x["vote"])
    if (
        votes.shape != (2, 64, 8, 4, 18)
        or votes.dtype.kind != "i"
        or votes.min() < -1
        or votes.max() > 1
    ):
        raise ValueError("Invalid signed decisions")
    signs = np.array([1, -1, -1, 1])
    target = np.outer(np.tile(signs, 2), signs)
    clean = (1 + votes * target[None, None, :, :, None]).mean(axis=(1, 2, 3)) / 2
    restore = np.array([[float(1 - e) for e in _residual(rho)] for rho in _FLIP])
    response = 0.5 + (2 * restore[..., None, None] - 1) * (clean - 0.5)
    return {
        "restore": restore,
        "calls": np.full_like(restore, 3.0),
        "response": response,
    }


def verify(x, z, y):
    selected = decisions()
    _check({k: z[k] for k in selected}, selected)
    result = recount(x)
    _check({k: y[k] for k in result}, result)
    return result


def report(*, save=False):
    import rtm_repair_memoconfirm_policy as p
    import rtm_repair_memonumeric_data as src

    sources = (7659, 7662, 7663)
    paths = (src.file(7659, "policy"), p.file(7662, "policy"), p.file(7663, "score"))
    result = verify(
        *(p.io.load(path, p.PINS[n]) for path, n in zip(paths, sources, strict=True))
    )
    metadata = {
        "run": 7664,
        "registration": p.REG,
        "sources": [p.PINS[n] for n in sources],
        "layout": "Convolve four audit counts. Derive residual error from the larger absolute count difference left unverified, then reconstruct response in the four balanced worlds.",
    }
    if save:
        p.io.save(p.file(7664, "verify"), metadata, result)
    return metadata, result


if __name__ == "__main__":
    report(save=True)
