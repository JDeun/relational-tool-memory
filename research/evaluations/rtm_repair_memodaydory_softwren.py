"""Finite audits after freezing a predictor. Exceptions need not be random."""

import json
from fractions import Fraction as Q
from math import comb

N = 32
ALPHA = Q(1, 20)


def hg(size, bad, n, h):
    if not (0 <= h <= bad and h <= n and n - h <= size - bad):
        return Q(0)
    return Q(comb(bad, h) * comb(size - bad, n - h), comb(size, n))


def miss(n, k):
    return hg(N, k, n, 0)


def audit(n):
    cap = max(k for k in range(N + 1) if miss(n, k) > ALPHA)
    # Compute the joint count law independently of the marginal miss formula.
    both = sum(
        Q(comb(4, j) * comb(N - 5, n - j - 1), comb(N, n)) for j in range(1, 5) if n > j
    )
    assert both == 1 - miss(n, 1) - miss(n, 4) + miss(n, 5)
    return {
        "n": n,
        "upper": cap,
        "unseen": str(Q(cap, N - n)) if n < N else None,
        "any": str(1 - miss(n, 5)),
        "critical": str(1 - miss(n, 1)),
        "ordinary": str(1 - miss(n, 4)),
        "both": str(both),
    }


def study():
    return {
        "rows": [audit(n) for n in range(N + 1)],
        "required": [
            min(n for n in range(N + 1) if miss(n, k) <= ALPHA) for k in (1, 4)
        ],
        "adaptive_lower": str((1 - ALPHA) * N),
    }


if __name__ == "__main__":
    print(json.dumps(study(), sort_keys=True))
