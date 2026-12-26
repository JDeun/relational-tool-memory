"""FLAX. Isolate the device correlation by masking source contributions."""

import json
from fractions import Fraction as F
from itertools import product

SIGNS = (-1, 1)
PAIRS = tuple(product(SIGNS, repeat=2))
MODES = ("both", "second", "none", "same", "whole")


def law(t, u, s, v, mode):
    """Exact probabilities in (--,-+,+-,++) order for a fixed latent quadruple.

    The two sensor outputs are independent given the latent signs and masks.
    Modes other than 'whole' leave the device term unchanged.
    """
    if mode not in MODES or any(z not in SIGNS for z in (t, u, s, v)):
        raise ValueError("expected four signs and a known masking mode")
    counts = [0] * 4
    for m, n in PAIRS:
        if mode == "whole":
            a, b = m * (t + s), n * (u + v)
        else:
            first = m if mode in ("both", "same") else 1
            second = 1 if mode == "none" else m if mode == "same" else n
            a, b = t + first * s, u + second * v
        for i, (x, y) in enumerate(PAIRS):
            counts[i] += (2 + x * a) * (2 + y * b)
    return tuple(F(k, 64) for k in counts)


def ideal(t, u):
    """Source-independent product law with sensor means t/2 and u/2."""
    return tuple(F((2 + x * t) * (2 + y * u), 16) for x, y in PAIRS)


def fair(rho, sign, mode):
    """T and U are fair with E[TU] = rho. Set S=T and V=sign*U."""
    rho = F(rho)
    if not -1 <= rho <= 1 or sign not in SIGNS:
        raise ValueError("invalid correlation or source orientation")
    result = [F(0)] * 4
    for t, u in PAIRS:
        weight = (1 + rho * t * u) / 4
        for i, p in enumerate(law(t, u, t, sign * u, mode)):
            result[i] += weight * p
    return tuple(result)


def slope(sign, mode):
    """For S=T, V=sign*U, match probability equals 1/2 + slope*rho."""
    return {
        "both": F(1, 8),
        "second": F(1, 4),
        "none": F(1 + sign, 4),
        "same": F(1 + sign, 8),
        "whole": F(0),
    }[mode]


def audit(mode):
    rows = []
    failures = []
    sensitive = []
    for t, u in PAIRS:
        distributions = set()
        for s, v in PAIRS:
            p = law(t, u, s, v, mode)
            if min(p) < 0 or sum(p) != 1:
                raise ArithmeticError("invalid distribution")
            distributions.add(p)
            rows.append([t, u, s, v, p])
            if p != ideal(t, u):
                failures.append([t, u, s, v, p, ideal(t, u)])
        if len(distributions) > 1:
            sensitive.append([t, u])
    examples = []
    for sign in SIGNS:
        coefficient = slope(sign, mode)
        for rho in (F(-1), F(0), F(1, 4), F(1)):
            p = fair(rho, sign, mode)
            match = p[0] + p[3]
            if match != F(1, 2) + coefficient * rho:
                raise ArithmeticError("match probability disagrees with the formula")
            examples.append(
                {
                    "sign": sign,
                    "rho": rho,
                    "law": p,
                    "match": match,
                    "slope": coefficient,
                }
            )
    return {
        "rows": rows,
        "source_sensitive_device_pairs": sensitive,
        "nonideal": len(failures),
        "first_nonideal": failures[0] if failures else None,
        "fair": examples,
    }


if __name__ == "__main__":
    report = {
        "experiment": "FLAX",
        "order": PAIRS,
        "row_fields": ["T", "U", "S", "V", "law"],
        "fair_formula": "S=T, V=sign*U, P(match)=1/2+slope*rho",
        "modes": {mode: audit(mode) for mode in MODES},
    }
    print(
        json.dumps(
            report, default=str, allow_nan=False, sort_keys=True, separators=(",", ":")
        )
    )
