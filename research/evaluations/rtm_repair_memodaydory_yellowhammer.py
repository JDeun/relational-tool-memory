"""YELLOWHAMMER. Conditional channel recovery and posterior-dependent test choice."""

import json
from fractions import Fraction as Q
from itertools import product

RATES = [Q(v, 16) for v in (12, 14, 15)]
COPY = [Q(i, 4) for i in range(5)]


def infer(a, b):
    rho = a - b
    return rho, None if rho == 1 else b / (1 - rho)


def benefit(p, a, b):
    # State E=Y has probability p. Rows have accuracies a and b.
    return max(p * a, (1 - p) * (1 - b)) + max(p * (1 - a), (1 - p) * b)


def channel(p, r, rho):
    a = rho + (1 - rho) * r
    b = (1 - rho) * r
    joint = (p * a, p * (1 - a), (1 - p) * (1 - b), (1 - p) * b)
    assert sum(joint) == 1
    return joint[0] / (joint[0] + joint[1]), joint[3] / (joint[2] + joint[3])


def study():
    out = {}
    singular = checks = 0
    for p, r, rho in product((Q(5, 8), Q(6, 8), Q(7, 8)), RATES, COPY):
        a, b = channel(p, r, rho)
        copied, recovered = infer(a, b)
        assert copied == rho and (recovered == r or copied == 1 and recovered is None)
        singular += recovered is None
        checks += 1
        choices = []
        for i in range(1, 32):
            u = Q(i, 32)
            extra = benefit(u, a, b)
            addr = benefit(u, Q(3, 4), Q(3, 4))
            assert min(extra, addr) >= max(u, 1 - u)
            choices.append("Z" if extra > addr else "W" if extra < addr else "=")
        key = f"{r},{rho}"
        row = {
            "a": str(a),
            "b": str(b),
            "choices": "".join(choices),
            "switch": "Z" in choices and "W" in choices,
        }
        assert out.setdefault(key, row) == row
    return {"checks": checks, "singular": singular, "test": out}


if __name__ == "__main__":
    print(json.dumps(study(), sort_keys=True))
