"""MARLIN. Exact evidence from noisy paid probes with known time gaps."""

import json
from fractions import Fraction as Q
from itertools import pairwise, product

SIGNS = (-1, 1)
KAPPA = Q(3, 5)
RATES = {"single": (Q(1, 4),), "mixture": (Q(1, 8), Q(3, 8))}


def paths(log, rates):
    """Average over one hidden rate per stream, then all latent state paths."""
    if not log:
        return Q(1)
    total = Q()
    for h in rates:
        for states in product(SIGNS, repeat=len(log)):
            p = Q(1, 2 * len(rates))
            for before, after in pairwise(states):
                p *= h if after != before else 1 - h
            for group, z in zip(states, log, strict=True):
                if z is not None:
                    p *= (1 + KAPPA * group * z) / 2
            total += p
    return total


def likelihood(log, rates):
    # Signed posterior mass, including transitions through unpaid ticks.
    result = Q()
    for h in rates:
        w, s = Q(1, len(rates)), Q()
        for z in log:
            if z is not None:
                w, s = (w + KAPPA * z * s) / 2, (s + KAPPA * z * w) / 2
            s *= 1 - 2 * h
        result += w
    return result


def pair_law(gap, rates):
    if gap < 1:
        raise ValueError("two distinct probe times required")
    law = {}
    for a, b in product(SIGNS, repeat=2):
        log = (a,) + (None,) * (gap - 1) + (b,)
        p = paths(log, rates)
        if p != likelihood(log, rates):
            raise ArithmeticError("pair filter mismatch")
        law[a, b] = p
    if sum(law.values()) != 1:
        raise ArithmeticError("incomplete pair law")
    return law


def moment(law):
    return sum(a * b * p for (a, b), p in law.items())


def signature(mean, variance, kappa2):
    """Equal mixture of decays mean ± sqrt(variance), including a single rate."""
    if not (
        0 < mean < 1 and 0 <= variance < min(mean, 1 - mean) ** 2 and 0 < kappa2 <= 1
    ):
        raise ValueError("require both decays strictly between zero and one")
    return tuple(
        kappa2 * x for x in (mean, mean**2 + variance, mean**3 + 3 * mean * variance)
    )


def determinant(rho):
    a, b, c = rho
    return a * c - b * b


def alternatives(rho):
    # A single rate reproducing the first two moments, allowing unknown kappa.
    a, b, c = rho
    ratio = b / a
    one = (ratio, Q(), a / ratio)
    # For two equally likely rates, 2m² - 3(b/a)m + c/a = 0.
    # Use the sum of roots and the registered first mixture's mean.
    mean = 3 * ratio / 2 - Q(1, 2)
    rival = (mean, mean * (ratio - mean), a / mean)
    if signature(*one)[:2] != (a, b) or signature(*one)[2] == c:
        raise ArithmeticError("single-rate witness failed")
    if mean == Q(1, 2) or signature(*rival) != rho:
        raise ArithmeticError("second mixture witness failed")
    return {
        name: {
            "mean": str(m),
            "variance": str(v),
            "kappa_squared": str(k),
            "rho": list(map(str, signature(m, v, k))),
            "determinant": str(determinant(signature(m, v, k))),
        }
        for name, (m, v, k) in (("single_fit", one), ("other_mixture", rival))
    }


def propensity(a, b):
    return Q(1, 4) if a == b else Q(3, 4)


def selective(rates, rho):
    total = paid = signed = corrected = weighted = Q()
    logs = {}
    for a, b, z in product(SIGNS, SIGNS, (*SIGNS, None)):
        # The skip is a single terminal record, with no fabricated response.
        q = propensity(a, b)
        action = q if z is not None else 1 - q
        log = (a, b, z)
        p = action * paths(log, rates)
        if p != action * likelihood(log, rates):
            raise ArithmeticError("adaptive filter mismatch")
        key = "".join({1: "+", -1: "-", None: "."}[x] for x in log)
        logs[key] = str(p)
        total += p
        if z is not None:
            paid += p
            signed += p * b * z
            weighted += p / q
            corrected += p * b * z / q
    if total != 1 or weighted != 1 or len(logs) != 12:
        raise ArithmeticError("invalid mass")
    expected = (rho[0] - rho[1] / 2) / (1 - rho[0] / 2)
    if signed / paid != expected or corrected != rho[0]:
        raise ArithmeticError("selection bias mismatch")
    return {
        "logs": logs,
        "paid": str(paid),
        "paid_correlation": str(signed / paid),
        "ipw_mass": str(weighted),
        "ipw_correlation": str(corrected),
    }


def audit():
    laws = {}
    rows = {}
    for name, rates in RATES.items():
        laws[name] = [pair_law(d, rates) for d in (1, 2, 3)]
        rho = tuple(map(moment, laws[name]))
        decay = [1 - 2 * h for h in rates]
        mean = sum(decay) / len(decay)
        variance = sum((x - mean) ** 2 for x in decay) / len(decay)
        if rho != signature(mean, variance, KAPPA**2):
            raise ArithmeticError("moment mismatch")
        if determinant(rho) != KAPPA**4 * variance * (mean**2 - variance):
            raise ArithmeticError("determinant mismatch")
        rows[name] = {
            "rates": list(map(str, rates)),
            "rho": list(map(str, rho)),
            "determinant": str(determinant(rho)),
            "gap_two_minus_collapsed": str(rho[1] - rho[0]),
            "pair_masses": [list(map(str, law.values())) for law in laws[name]],
            "selective": selective(rates, rho),
        }
        if name == "mixture":
            rows["unknown_kappa"] = alternatives(rho)
    same = [a == b for a, b in zip(laws["single"], laws["mixture"], strict=True)]
    if same != [True, False, False]:
        raise ArithmeticError("gap aliases differ")
    return {
        "pair_order": ["--", "-+", "+-", "++"],
        "gaps": [1, 2, 3],
        "same_law": same,
        "kappa": str(KAPPA),
        **rows,
    }


if __name__ == "__main__":
    print(json.dumps(audit(), sort_keys=True, allow_nan=False))
