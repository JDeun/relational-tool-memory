"""NIOBIUM. Exact prediction limits after paired calibration and drift.

All enumeration uses integer probability numerators with a common denominator.
Counts in calibration rows refer to ZR when matched, Z alone otherwise. The
complementary sign R is fair independent of ZR and can be integrated out.
No selected decision is given the latent world or a different question's answer.
"""

import json
from fractions import Fraction as F
from itertools import product
from math import comb

S = (-1, 1)
HIDDEN = tuple(product(S, repeat=2))
TRUTHS = tuple((a, b, a * b, w) for a, b, w in product(S, repeat=3))
CASES = tuple(product((-2, 0, 2), S, S))
N = 5
M = 7
# Old (H,D), N/P/C, independent transition signs and calibration counts,
# conditional (H',D') transitions. Current truth and X/Y/J votes follow.
HISTORY_DEN = 8 * 4**N * 4 * 6 * 4 * 30**M * 270**M * 10**2
CASE_DEN = 2 * 8 * 2 * 4**2 * 8**2


def count(n, k, positive, denominator):
    return comb(n, k) * positive**k * (denominator - positive) ** (n - k)


def old(nplus, p, c):
    return tuple(
        (2 + h) * count(N, nplus, 2 + h * d, 4) * (2 + p * h) * (3 + 2 * c * d)
        for h, d in HIDDEN
    )


def transitions(ka, kb, matched):
    # Integrated calibration probabilities and the two independent flips.
    # E[ZR] = ±2/15 and ±32/135. Without R, fresh G erases both signs.
    kernels = []
    for k, half, strength in ((ka, 15, 2), (kb, 135, 32)):
        weights = [
            count(M, k, half + sign * strength * matched, 2 * half) for sign in S
        ]
        kernels.append(
            {
                parity: sum(
                    weight * (5 + 4 * sign * parity)
                    for sign, weight in zip(S, weights, strict=True)
                )
                for parity in S
            }
        )
    return tuple(
        tuple(kernels[0][h * h1] * kernels[1][d * d1] for h, d in HIDDEN)
        for h1, d1 in HIDDEN
    )


def propagate(prior, kernel):
    return tuple(sum(w * k for w, k in zip(prior, row, strict=True)) for row in kernel)


def new_case(x, y, j):
    """Current truth and vote likelihoods for each new (H',D') pair."""
    return tuple(
        tuple(
            (4 + 3 * h * ab)
            * count(2, 1 + x // 2, 2 + a * w, 4)
            * (4 + 3 * y * b * w * d)
            * (4 + 3 * j * w)
            for h, d in HIDDEN
        )
        for a, b, ab, w in TRUTHS
    )


def direct(weights, case):
    """Common-denominator posterior from the seven input terms.

    u=U/5, v=V/4, t=T/4, (h,d,k)=(H,D,K)/total. The common
    normalization 1+3uvk/4 has numerator z on denominator 80*total.
    """
    x, y, j = case
    u, v, t = 2 * x, 3 * y, 3 * j
    total = sum(weights)
    h, d, k = (
        sum(w * s for w, s in zip(weights, col, strict=True))
        for col in zip(*[(i, jj, i * jj) for i, jj in HIDDEN], strict=True)
    )
    z = 80 * total + 3 * u * v * k
    return (
        t * (16 * u * total + 15 * v * k),
        t * (20 * v * d + 12 * u * h),
        4 * (4 * u * v * d + 60 * h),
        t * z,
    ), 4 * z


POS = tuple(tuple(i for i, t in enumerate(TRUTHS) if t[q] == 1) for q in range(4))


def evaluate(cells, formula):
    """Return raw masses for sign, average-first and joint-first choices."""
    mass = sum(cells)
    yes = tuple(sum(cells[i] for i in ids) for ids in POS)
    nums, den = formula
    assert den > 0 and all(
        (2 * v - mass) * den == n * mass for v, n in zip(yes, nums, strict=True)
    )
    sign = tuple(1 if n >= 0 else -1 for n in nums)
    joint = dict(zip(TRUTHS, cells, strict=True))

    def hits(action):
        return tuple(
            y if s == 1 else mass - y for s, y in zip(action, yes, strict=True)
        )

    counts = {a: sum(hits(a)) for a in TRUTHS}
    # Non-truth actions are allowed. Of these, only the ordinary sign
    # decision can win because all have joint mass zero and + wins ties.
    counts[sign] = sum(hits(sign))
    avg = max(counts, key=lambda a: (counts[a], joint.get(a, 0), a))
    full = max(TRUTHS, key=lambda a: (joint[a], counts[a], a))
    assert counts[avg] == counts[sign]
    scores = {
        name: (hits(a), joint.get(a, 0), mass if a not in joint else 0)
        for name, a in (("sign", sign), ("hit", avg), ("joint", full))
    }
    events = {
        "conflict": joint.get(avg, 0) < joint[full],
        "tie_hit": 0 in nums,
        "tie_joint": cells.count(joint[full]) > 1,
        "sign_changed": sign != avg,
    }
    return scores, events


def audit(matched):
    kernels = [
        transitions(ka, kb, matched) for ka, kb in product(range(M + 1), repeat=2)
    ]
    likelihood = {case: new_case(*case) for case in CASES}
    methods = {name: [0] * 6 for name in ("sign", "hit", "joint")}
    flags = dict.fromkeys(("conflict", "tie_hit", "tie_joint", "sign_changed"), 0)
    total = rows = 0
    for key in product(range(N + 1), S, S):
        prior = old(*key)
        for kernel in kernels:
            weights = propagate(prior, kernel)
            for case, table in likelihood.items():
                cells = propagate(weights, table)
                mass = sum(cells)
                total += mass
                rows += 1
                scores, events = evaluate(cells, direct(weights, case))
                for name, (qhit, joint, invalid) in scores.items():
                    for i, v in enumerate((*qhit, joint, invalid)):
                        methods[name][i] += v
                for name, event in events.items():
                    if event:
                        flags[name] += mass
    assert total == HISTORY_DEN * CASE_DEN
    return {
        "rows": rows,
        "mass": F(total, HISTORY_DEN * CASE_DEN),
        **{k: F(v, total) for k, v in flags.items()},
        "scores": {
            k: {
                "hit": F(sum(values[:4]), 4 * total),
                "qhit": [F(v, total) for v in values[:4]],
                "joint": F(values[4], total),
                "invalid": F(values[5], total),
            }
            for k, values in methods.items()
        },
    }


if __name__ == "__main__":
    print(
        json.dumps(
            {"matched": audit(True), "ignored": audit(False)},
            default=str,
            sort_keys=True,
        )
    )
