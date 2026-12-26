"""AGATE. Identify noisy copied signs without observing device labels."""

import json
from fractions import Fraction as Q
from itertools import product
from math import isqrt, prod

WORLDS = {"A": (Q(0), Q(1, 8)), "B": (Q(5, 12), Q(1, 4))}


def joint(word, rho, e, external=False):
    """Joint masses for L=0,1. An external final sign gets fresh noise."""
    if not word or external and len(word) < 2:
        raise ValueError("need an original sign")
    primary = word[:-1] if external else word

    def mass(device):
        def prob(x):
            return 1 - e if x == device else e

        fresh = prod(map(prob, primary))
        copied = prob(primary[0]) if len(set(primary)) == 1 else 0
        common = (1 - rho) * fresh + rho * copied
        return common * (prob(word[-1]) if external else 1) / 2

    return (mass(0), mass(1))


def law(n, rho, e, external=False):
    result = {
        "".join(map(str, word)): joint(word, rho, e, external)
        for word in product((0, 1), repeat=n)
    }
    if tuple(map(sum, zip(*result.values(), strict=True))) != (Q(1, 2), Q(1, 2)):
        raise ArithmeticError("mass")
    return result


def moment(rows):
    return sum((-1) ** word.count("0") * sum(pair) for word, pair in rows.items())


def recover(second, fourth):
    # t=(1-2e)^2. The pair and four-way moments are rho+(1-rho)t^j.
    if not 0 <= second <= 1 or not second**2 <= fourth <= second:
        raise ValueError("unattainable moments")
    if second == 1:
        return {"identified": False, "singular": "all_copied_or_zero_or_full_error"}
    t = (second - fourth) / (1 - second)
    rho = (second - t) / (1 - t)
    root = Q(isqrt(t.numerator), isqrt(t.denominator))
    result = {"identified": True, "rho": rho, "squared_bias": t}
    if root * root == t:
        # Both orientations work without a known sign convention.
        result.update(e=(1 - root) / 2, reverse_e=(1 + root) / 2)
    return result


def contrast(n, external=False):
    a, b = [law(n, *cfg, external) for cfg in WORLDS.values()]
    tv = Q(0)
    delta = Q(0)
    distribution = {}
    device = {name: {k: Q(0) for k in ("own", "wrong", "mix")} for name in WORLDS}
    for w in a:
        x, y = a[w], b[w]
        p, q = sum(x), sum(y)
        pa, pb = x[1] / p, y[1] / q
        pm = (x[1] + y[1]) / (p + q)
        tv += abs(p - q) / 2
        delta += abs(pa - pb) * (p + q) / 2
        distribution[w] = {
            "A": p,
            "B": q,
            "L1_A": pa,
            "L1_B": pb,
            "posterior_A": p / (p + q),
        }
        for label, truth, own, wrong in (("A", x, pa, pb), ("B", y, pb, pa)):
            for key, belief in zip(
                ("own", "wrong", "mix"), (own, wrong, pm), strict=True
            ):
                device[label][key] += truth[int(2 * belief >= 1)]
    example = max(
        distribution,
        key=lambda w: abs(distribution[w]["L1_A"] - distribution[w]["L1_B"]),
    )
    best = distribution[example]
    return {
        "tv": tv,
        "explanation": (1 + tv) / 2,
        "device": device,
        "mean_gap": delta,
        "max_gap": abs(best["L1_A"] - best["L1_B"]),
        "word": example,
        "distribution": distribution,
        "moments": {"A": moment(a), "B": moment(b)},
    }


def study():
    grid = {n: contrast(n) for n in range(1, 7)}
    control = contrast(2, True)
    results = {}
    for name, (rho, e) in WORLDS.items():
        second, fourth = (grid[n]["moments"][name] for n in (2, 4))
        fitted = recover(second, fourth)
        t = control["moments"][name]
        if (fitted["rho"], fitted["e"]) != (rho, e) or t != fitted["squared_bias"]:
            raise ArithmeticError("independent recovery")
        fitted["rho_cross"] = (second - t) / (1 - t)
        results[name] = fitted
    return {
        "grid": grid,
        "external": control,
        "recovered": results,
        "singular": recover(Q(1), Q(1)),
    }


if __name__ == "__main__":
    print(json.dumps(study(), sort_keys=True, default=float, allow_nan=False))
