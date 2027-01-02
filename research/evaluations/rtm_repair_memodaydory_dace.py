"""DACE. Identify a two-rate population with an unknown common probe reliability."""

import json
from fractions import Fraction as Q
from itertools import combinations, pairwise, product
from math import isqrt, prod
from typing import NamedTuple

SIGNS = (-1, 1)
FOUR = (0, 1, 2, 3)
SPARSE = (0, 1, 2, 4)


class Population(NamedTuple):
    low: Q
    high: Q
    weight: Q
    kappa2: Q

    def scaled(self, factor):
        return self._replace(kappa2=self.kappa2 * factor**2)

    def description(self):
        return {k: str(v) for k, v in self._asdict().items()}


A = Population(Q(1, 4), Q(3, 4), Q(3, 4), Q(1, 2))
B = Population(Q(1, 8), Q(2, 3), Q(64, 91), Q(21, 32))


def observations(model, ticks):
    """Sum hidden paths. Pair each path with its negative so irrational κ cancels."""
    if not ticks or ticks[0] < 0 or any(j <= i for i, j in pairwise(ticks)):
        raise ValueError("strictly increasing observation times required")
    result = dict.fromkeys(product(SIGNS, repeat=len(ticks)), Q())
    for decay, weight in ((model.low, model.weight), (model.high, 1 - model.weight)):
        # Fix G_0=+1. Both starting signs have equal mass.
        for tail in product(SIGNS, repeat=ticks[-1]):
            path = (1, *tail)
            mass = weight * prod((1 + decay * x * y) / 2 for x, y in pairwise(path))
            for z in result:
                # The product of emission likelihoods has form even + κ*odd.
                # Averaging the global sign removes exactly the odd part.
                even, odd = Q(1), Q()
                for i, bit in zip(ticks, z, strict=True):
                    direction = bit * path[i]
                    even, odd = (
                        (even + direction * model.kappa2 * odd) / 2,
                        (odd + direction * even) / 2,
                    )
                result[z] += mass * even
    if sum(result.values()) != 1 or min(result.values()) < 0:
        raise ArithmeticError("observation law is not normalized")
    return result


def moment(law, indices):
    return sum(p * prod(z[i] for i in indices) for z, p in law.items())


def pair_moments(law, ticks):
    out = {}
    for i, j in combinations(range(len(ticks)), 2):
        d = ticks[j] - ticks[i]
        m = moment(law, (i, j))
        if d in out and out[d] != m:
            raise ArithmeticError("nonstationary pair")
        out[d] = m
    return tuple(out[d] for d in range(1, len(out) + 1))


def resolve(sigma, pi, kappa2, rho1):
    """Recover ordered decays. The registered witnesses have rational roots."""
    disc = sigma * sigma - 4 * pi
    if disc <= 0 or not 0 < kappa2 <= 1:
        raise ValueError("degenerate or invalid mixture")
    gap = Q(isqrt(disc.numerator), isqrt(disc.denominator))
    if gap**2 != disc:
        raise ValueError("algebraic root outside this rational audit")
    lo, hi = (sigma - gap) / 2, (sigma + gap) / 2
    p = (hi - rho1 / kappa2) / gap
    if not 0 < lo < hi < 1 or not 0 < p < 1:
        raise ValueError("not an interior two-rate population")
    return Population(lo, hi, p, kappa2)


def from_pairs(rho):
    a, b, c, d = rho
    # rho[j+2] = sigma*rho[j+1] - pi*rho[j].
    det = a * c - b * b
    if det <= 0:
        raise ValueError("singular shifted moments")
    sigma = (a * d - b * c) / det
    pi = (b * d - c * c) / det
    if pi <= 0:
        raise ValueError("nonpositive decay product")
    return resolve(sigma, pi, (sigma * a - b) / pi, a)


def from_four(rho, fourth):
    # G0 G1 G2 G3 is a product of two independent one-tick increments
    # conditional on the rate, so fourth = κ² rho[2] in lag notation.
    a, b, c = rho
    if b <= 0 or fourth <= 0:
        raise ValueError("missing reliability signal")
    kappa2 = fourth / b
    m, n, o = a / kappa2, b / kappa2, c / kappa2
    var = n - m * m
    if var <= 0:
        raise ValueError("singular moments")
    sigma = (o - m * n) / var
    return resolve(sigma, sigma * m - n, kappa2, a)


def subset_audit():
    # A leaf of any adaptive schedule is one such marginal event multiplied
    # by probabilities of decisions made from the already observed prefix.
    result = {}
    for count in range(1, 5):
        n = changed = total = 0
        for ticks in combinations(FOUR, count):
            left, right = (observations(pop, ticks) for pop in (A, B))
            n += 1
            total += len(left)
            changed += sum(left[z] != right[z] for z in left)
        if (count <= 3 and changed) or (count == 4 and changed == 0):
            raise ArithmeticError("unexpected observation alias")
        result[count] = {"schedules": n, "masses": total, "different": changed}
    return result


def identify(pop):
    rho = tuple(moment(observations(pop, (0, d)), (0, 1)) for d in range(1, 5))
    narrow = observations(pop, FOUR)
    triplet = pair_moments(narrow, FOUR)
    fourth = moment(narrow, FOUR)
    sparse = pair_moments(observations(pop, SPARSE), SPARSE)
    if triplet != rho[:3] or sparse != rho:
        raise ArithmeticError("schedule disagreement")
    by_pairs = from_pairs(rho)
    by_four = from_four(triplet, fourth)
    if by_pairs != pop or by_four != pop:
        raise ArithmeticError("population mismatch")
    return {
        "rho": list(map(str, rho)),
        "fourth": str(fourth),
        "shifted_determinant": str(rho[0] * rho[2] - rho[1] ** 2),
        "from_pairs": by_pairs.description(),
        "from_four": by_four.description(),
        "sparse_rho": list(map(str, sparse)),
    }


def contrast(scale):
    left, right = (model.scaled(scale) for model in (A, B))
    pair = [moment(observations(p, (0, 4)), (0, 1)) for p in (left, right)]
    fourth = [moment(observations(p, FOUR), FOUR) for p in (left, right)]
    return abs(pair[0] - pair[1]), abs(fourth[0] - fourth[1])


def audit():
    base_pair, base_fourth = contrast(Q(1))
    if not base_pair or not base_fourth:
        raise ArithmeticError("no separation")
    cases = []
    for b in (Q(1), Q(1, 2), Q(1, 4)):
        pair, fourth = contrast(b)
        if pair != base_pair * b**2 or fourth != base_fourth * b**4:
            raise ArithmeticError("incorrect attenuation")
        cases.append(
            {
                "kappa_scale": str(b),
                "gap4_difference": str(pair),
                "fourth_difference": str(fourth),
            }
        )
    return {
        "subsets": subset_audit(),
        "A": identify(A),
        "B": identify(B),
        "attenuation": cases,
        "sparse_schedule": SPARSE,
    }


if __name__ == "__main__":
    print(json.dumps(audit(), sort_keys=True, allow_nan=False))
