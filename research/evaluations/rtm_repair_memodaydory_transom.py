"""TRANSOM. Exact value of a nuisance bit for diagnosing coupled errors."""

import json
from fractions import Fraction as F
from itertools import product

HALF = F(1, 2)
ERROR = F(1, 4)
COST = F(1, 32)
BITS = (0, 1)
POLICIES = ("always", "ignore", "selective")


def bernoulli(p, bit):
    return p if bit else 1 - p


def population(q, r):
    """Joint law indexed by observed X, observed Z and the unobserved A."""
    if not 0 <= q <= 1 or not 0 <= r <= ERROR:
        raise ValueError("Invalid nuisance prevalence or joint error rate")
    errors = ((HALF + r, ERROR - r), (ERROR - r, r))
    joint = dict.fromkeys(product(BITS, repeat=3), F(0))
    for a, b, e, f in product(BITS, repeat=4):
        joint[a ^ e, b ^ f, a] += HALF * bernoulli(q, b) * errors[e][f]
    if sum(joint.values()) != 1 or min(joint.values()) < 0:
        raise ArithmeticError("Invalid population mass")
    return joint


def analytic(q, r):
    # Uniform A makes X independent of (E,Z). Conditional variance of the
    # posterior equals the reduction in Brier loss.
    q, r = F(q), F(r)
    p = ERROR + q / 2
    cov = (1 - 2 * q) * (r - ERROR**2)
    error_by_z = (ERROR - cov / (1 - p), ERROR + cov / p)
    brier_drop = cov**2 / (p * (1 - p))
    # Flip X on a Z cell iff 2 Pr(E=1,Z=z) > Pr(Z=z). At most one
    # cell can meet this strict inequality. Ties leave hit rate unchanged.
    gain = max(F(0), 2 * r * abs(1 - 2 * q) - ERROR)
    return p, error_by_z, brier_drop, gain


def conditional(joint, x):
    """Decide whether to buy Z from the visible X and known distribution."""
    mass = [sum(joint[x, z, a] for a in BITS) for z in BITS]
    base = sum(joint[x, z, 1] for z in BITS) / sum(mass)
    refined = [joint[x, z, 1] / mass[z] for z in BITS]
    # The expectation is taken before observing Z.
    gain = sum(max(joint[x, z, a] for a in BITS) for z in BITS) / sum(mass) - max(
        base, 1 - base
    )
    return base, refined, gain


def decide(score):
    return int(score > HALF)


def evaluate(q, r):
    q, r = F(q), F(r)
    joint = population(q, r)
    p, error_by_z, drop, gain = analytic(q, r)
    by_x = [conditional(joint, x) for x in BITS]
    for x, (prior, posterior, value) in enumerate(by_x):
        if prior != bernoulli(ERROR, 1 - x) or value != gain:
            raise ArithmeticError("Conditional prior or observation value mismatch")
        for z in BITS:
            if sum(joint[x, z, a] for a in BITS) != HALF * bernoulli(p, z):
                raise ArithmeticError("Observed pair probability mismatch")
            if posterior[z] != bernoulli(error_by_z[z], 1 - x):
                raise ArithmeticError("Posterior mismatch")

    results = {}
    for policy in POLICIES:
        accuracy = brier = rate = ties = F(0)
        for (x, z, a), prob in joint.items():
            prior, posterior, value = by_x[x]
            read = policy == "always" or (policy == "selective" and value > COST)
            score = posterior[z] if read else prior
            accuracy += prob * (decide(score) == a)
            brier += prob * (score - a) ** 2
            rate += prob * read
            ties += prob * (score == HALF)
        results[policy] = {
            "accuracy": accuracy,
            "brier": brier,
            "rate": rate,
            "net": accuracy - COST * rate,
            "ties": ties,
        }
        take = policy == "always" or (policy == "selective" and gain > COST)
        if (accuracy, brier, rate) != (
            1 - ERROR + take * gain,
            ERROR * (1 - ERROR) - take * drop,
            F(take),
        ):
            raise ArithmeticError("Policy risk mismatch")

    changed = any(score != base for base, refined, _ in by_x for score in refined)
    if changed != (drop > 0) or changed != (q != HALF and r != ERROR**2):
        raise ArithmeticError("Irrelevance boundary mismatch")
    return {
        "q": q,
        "r": r,
        "probZ1": p,
        "errorGivenZ": error_by_z,
        "gainGivenX": [row[2] for row in by_x],
        "brierDrop": drop,
        "gain": gain,
        "policies": results,
    }


def report():
    grid = {
        (F(i, 32), F(j, 64)): evaluate(F(i, 32), F(j, 64))
        for i, j in product(range(33), range(17))
    }
    counts = {
        "neither": sum(v["brierDrop"] == 0 for v in grid.values()),
        "brierOnly": sum(v["brierDrop"] > 0 and not v["gain"] for v in grid.values()),
        "both": sum(v["gain"] > 0 for v in grid.values()),
    }
    if sum(counts.values()) != len(grid):
        raise ArithmeticError("Nonexhaustive classes")
    selected = [grid[F(i, 4), r] for i, r in product(range(5), (F(0), ERROR**2, ERROR))]
    means = {
        k: {
            key: sum(v["policies"][k][key] for v in selected) / len(selected)
            for key in ("accuracy", "brier", "rate", "net")
        }
        for k in POLICIES
    }
    return {
        "grid": {
            "size": len(grid),
            "classes": counts,
            "buy": sum(v["gain"] > COST for v in grid.values()),
            "costTies": sum(v["gain"] == COST for v in grid.values()),
            "posteriorTies": sum(
                v["policies"]["always"]["ties"] > 0 for v in grid.values()
            ),
            "unequalValueByX": sum(
                v["gainGivenX"][0] != v["gainGivenX"][1] for v in grid.values()
            ),
        },
        "cost": COST,
        "means": means,
        "environments": selected,
        "costTieExample": grid[F(0), F(9, 64)],
    }


if __name__ == "__main__":
    print(json.dumps(report(), default=str, sort_keys=True, indent=2))
