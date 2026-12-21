"""R6891. Audit blind forecasts by summing exact latent state likelihoods."""

from fractions import Fraction
from itertools import product

import numpy as np

PANELS = (((9, 10), (3, 4)), ((4, 5), (5, 8)))
SIGNS = tuple(product((-1, 1), repeat=2))
COUPLINGS = (1, 0, -1)
TOL = Fraction(1, 10**12)


def joint(quality):
    """Count each reply pair, and each reply with either positive target."""
    table = np.zeros((3, 4, 3), dtype=np.int64)
    for j, relation in enumerate(COUPLINGS):
        for a, b in SIGNS:
            # The four latent pairs have weights 2/4 or 0/4 when coupled,
            # and 1/4 each under the independence hypothesis.
            for r, reply in enumerate(SIGNS):
                count = 1 + relation * a * b
                for bit, seen, (right, total) in zip(
                    (a, b), reply, quality, strict=True
                ):
                    count *= right if bit == seen else total - right
                table[j, r] += (count, count * int(a == 1), count * int(b == 1))
    if not (table[..., 0].sum(-1) == 4 * quality[0][1] * quality[1][1]).all():
        raise ValueError("Inconsistent latent law")
    return table


def likelihoods(table):
    """Ordered-sequence counts with all denominators common across hypotheses."""
    same = table[:, 0, 0] + table[:, 3, 0]
    different = table[:, 1, 0] + table[:, 2, 0]
    return {
        (n, k): tuple(
            int(s) ** k * int(d) ** (n - k)
            for s, d in zip(same, different, strict=True)
        )
        for n in range(21)
        for k in range(n + 1)
    }


def prior_weights(old, new):
    """Integrate the old sign and transition without a point estimate."""
    plus, _, minus = old
    # Transition numerator rows over six: same, independent, reversed.
    after = (3 * plus + minus, 2 * (plus + minus), plus + 3 * minus)
    return (
        (0, 1, 0),
        (plus, 0, minus),
        (plus * new[0], 0, minus * new[2]),
        tuple(a * b for a, b in zip(after, new, strict=True)),
        new,
    )


def first_override(table, likelihood):
    """Search all fresh histories exactly, including both matching and opposing signs."""
    for (n, _), weights in sorted(likelihood.items()):
        for i, (_, weak) in enumerate(SIGNS):
            total, _, yes = np.asarray(weights, dtype=object) @ table[:, i].astype(
                object
            )
            if -weak * (Fraction(yes, total) - Fraction(1, 2)) > TOL:
                return n
    raise ValueError("No strict weak-side override in registered range")


def reconstruct(index, quality):
    table = joint(quality)
    # A mixture cannot reverse the strong choice if each pure coupling has
    # the same strict sign for the unnormalized positive-minus-negative mass.
    if ((2 * table[..., 1] - table[..., 0]) * np.array(SIGNS)[:, 0] <= 0).any():
        raise ValueError("Strong-side sign is not preserved for every coupling")
    likelihood = likelihoods(table)
    weights = np.array(
        [prior_weights(likelihood[16, i], likelihood[n, k]) for i, n, k in index],
        dtype=object,
    )
    # Incorporate the two evaluation replies once through the marginal counts.
    counts = (weights @ table.reshape(3, 12).astype(object)).reshape(
        len(index), 5, 4, 3
    )
    probability = (counts[..., 1:] / counts[..., :1]).astype(np.float64)
    return probability, first_override(table, likelihood)


def verify(policy, score):
    index, prob, first = policy["index"], policy["prob"], score["first"]
    if (
        index.shape != (3927, 3)
        or index.dtype.kind not in "iu"
        or prob.shape != (2, 3927, 5, 4, 2)
        or prob.dtype.kind != "f"
        or not np.isfinite(prob).all()
        or prob.min() < 0
        or prob.max() > 1
        or first.shape != (2,)
        or first.dtype.kind not in "iu"
    ):
        raise ValueError("Invalid probability panel or boundary")
    legal = {(i, n, k) for i in range(17) for n in range(21) for k in range(n + 1)}
    if set(map(tuple, index)) != legal:
        raise ValueError("Missing, repeated or invalid agreement counts")
    reconstructed = [reconstruct(index, quality) for quality in PANELS]
    expected = np.stack([p for p, _ in reconstructed])
    boundary = np.array([n for _, n in reconstructed])
    errors = abs(prob - expected).max(axis=(1, 3, 4))
    if errors.max() > float(TOL):
        raise ValueError("Blind forecast disagrees with latent-state calculation")
    if not np.array_equal(boundary, first):
        raise ValueError("Incorrect fresh override threshold")
    strong = ((prob[..., 0] - 0.5) * np.array(SIGNS)[:, 0]).min(axis=(1, 3))
    if strong.min() <= float(TOL):
        raise ValueError("The less accurate probe displaced the stronger one")
    return {
        "maxError": np.asarray(errors.max()),
        "error": errors,
        "first": boundary,
        "minStrongMargin": strong,
        "checked": np.asarray(prob.size),
        "passed": np.asarray(True),
    }


def report():
    import rtm_repair_trustshift_policy as src

    policy = src.io.load(src.file(6889, "policy"), src.PINS[6889])
    score = src.io.load(src.file(6890, "score"), src.PINS[6890])
    return {
        "run": 6891,
        "registration": src.REG,
        "sources": [src.PINS[6889], src.PINS[6890]],
        "layout": (
            "Integer likelihoods over four latent pairs and three couplings. "
            "Error and minimum strong-side signed probability margin by quality "
            "panel and reader. First strict weak-side override by panel."
        ),
    }, verify(policy, score)


if __name__ == "__main__":
    import rtm_repair_trustshift_policy as src

    src.io.save(src.file(6891, "check"), *report())
