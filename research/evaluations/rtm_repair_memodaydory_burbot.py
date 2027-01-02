"""BURBOT. Choose one Gaussian experiment before any outcomes are observed."""

import json
from collections import Counter
from fractions import Fraction as Q
from itertools import combinations, product
from math import asin, fsum, pi, sqrt
from typing import NamedTuple

TOL = 1e-12
VARIANCES = (Q(1, 4), Q(1), Q(4))
FEES = (Q(), Q(1, 32))
# All nonzero vectors below stand for their unit-normalized directions.
QUERIES = ((1, 0, 0), (1, 1, 1))
AXES = tuple(tuple(int(i == j) for i in range(3)) for j in range(3))
PAIRS = tuple(
    (
        f"e{i + 1}{'+' if sign == 1 else '-'}e{j + 1}",
        tuple(int(k == i) + sign * int(k == j) for k in range(3)),
    )
    for i, j in combinations(range(3), 2)
    for sign in (1, -1)
)
ACTIONS = (("stop", (0, 0, 0)), *((f"e{i + 1}", v) for i, v in enumerate(AXES)), *PAIRS)
NAMES = tuple(label for label, _ in ACTIONS)


def dot(x, y):
    return sum(a * b for a, b in zip(x, y, strict=True))


def posterior_variances(counts, noise, direction):
    """Exact normalized Schur complements for the two targets.

    Multiplying the measurement by ||direction|| also multiplies its
    noise variance by ||direction||^2. The zero vector denotes stopping.
    """
    if noise <= 0 or len(counts) != 3 or any(n < 0 for n in counts):
        raise ValueError("invalid Gaussian design")
    diagonal = tuple(Q(1, n + 1) for n in counts)
    projected = tuple(p * a for p, a in zip(diagonal, direction, strict=True))
    denominator = dot(projected, direction) + noise * dot(direction, direction)
    result = []
    for q in QUERIES:
        before = sum(p * v * v for p, v in zip(diagonal, q, strict=True))
        reduction = dot(projected, q) ** 2 / denominator if denominator else Q()
        variance = (before - reduction) / dot(q, q)
        if not 0 <= variance <= 1:
            raise ArithmeticError("invalid posterior variance")
        result.append(variance)
    return tuple(result)


def sign_hit(v):
    """Unconditional accuracy for a prior-unit-variance scalar target.

    T = posterior mean + independent error. Before seeing any data,
    Cov(T,mean) = Var(mean) = 1-v, so the correlation is sqrt(1-v).
    Gaussian sign agreement equals 1/2+asin(correlation)/pi. At v=1
    the posterior mean is constant and either fixed sign hits half the time.
    """
    if not 0 <= v <= 1:
        raise ValueError("variance is outside [0,1]")
    rate = 0.5 + asin(sqrt(1 - v)) / pi
    if abs(rate - (1 - asin(sqrt(v)) / pi)) > TOL:
        raise ArithmeticError("inconsistent sign probability")
    return rate


class ActionValue(NamedTuple):
    variances: tuple
    hits: tuple


def evaluate(counts, noise):
    result = []
    for _, direction in ACTIONS:
        variances = posterior_variances(counts, noise, direction)
        result.append(ActionValue(variances, tuple(map(sign_hit, variances))))
    return result


def optima(utilities):
    # Relative to the global best, not transitive pairwise ties.
    peak = max(utilities)
    return tuple(i for i, value in enumerate(utilities) if peak - value <= TOL)


class Choice(NamedTuple):
    counts: tuple
    noise: Q
    sign_opt: tuple
    mse_opt: tuple
    sign_regret: float
    mse_regret: Q
    sign_net: tuple
    mse_with_cost: tuple
    values: list


def compare(counts, noise, values, fee):
    cost = tuple(fee if i else Q() for i in range(len(values)))
    sign_net = tuple(fsum(v.hits) - float(c) for v, c in zip(values, cost, strict=True))
    # Each query's prior MSE is one. Minimizing MSE + fee equals maximizing
    # 2 - MSE - fee, with the fee paid just once for either objective.
    loss = tuple(sum(v.variances) + c for v, c in zip(values, cost, strict=True))
    s = optima(sign_net)
    m = optima(tuple(-v for v in loss))
    regret = 0.0 if m[0] in s else sign_net[s[0]] - sign_net[m[0]]
    return Choice(
        counts, noise, s, m, regret, loss[s[0]] - loss[m[0]], sign_net, loss, values
    )


def example(row):
    def option(i):
        v = row.values[i]
        return {
            "action": NAMES[i],
            "variances": list(map(str, v.variances)),
            "hit_probabilities": v.hits,
            "sign_net": row.sign_net[i],
            "mse_with_cost": str(row.mse_with_cost[i]),
        }

    return {
        "counts": row.counts,
        "noise_variance": str(row.noise),
        "sign_optima": [NAMES[i] for i in row.sign_opt],
        "mse_optima": [NAMES[i] for i in row.mse_opt],
        "sign_choice": option(row.sign_opt[0]),
        "mse_choice": option(row.mse_opt[0]),
        "sign_net_loss": row.sign_regret,
        "extra_mse_with_cost": str(row.mse_regret),
    }


def summarize(rows):
    changed = [r for r in rows if r.sign_opt[0] != r.mse_opt[0]]
    disjoint = [r for r in rows if set(r.sign_opt).isdisjoint(r.mse_opt)]
    regrets = [r.sign_regret for r in rows]
    if any(v < 0 for v in regrets) or len(disjoint) > len(changed):
        raise ArithmeticError("inconsistent comparison")
    return {
        "settings": len(rows),
        "different": len(changed),
        "disjoint": len(disjoint),
        "different_but_overlap": len(changed) - len(disjoint),
        "strict_sign_loss": sum(v > 0 for v in regrets),
        "sign_net_loss_sum": fsum(regrets),
        "sign_net_loss_mean": fsum(regrets) / len(rows),
        "sign_net_loss_max": max(regrets),
        "sign_choices": dict(Counter(NAMES[r.sign_opt[0]] for r in rows)),
        "mse_choices": dict(Counter(NAMES[r.mse_opt[0]] for r in rows)),
        "largest_disjoint_example": example(max(disjoint, key=lambda r: r.sign_regret))
        if disjoint
        else None,
    }


def report(rows):
    return {
        "all": summarize(rows),
        "by_noise_variance": {
            str(v): summarize([r for r in rows if r.noise == v]) for v in VARIANCES
        },
        # Compact enumeration preserves both complete optimal sets, so a tie
        # resolution can be distinguished from incompatible objectives.
        "different_cases": [
            [r.counts, str(r.noise), r.sign_opt, r.mse_opt, r.sign_regret]
            for r in rows
            if r.sign_opt[0] != r.mse_opt[0]
        ],
    }


def audit():
    rows = {fee: [] for fee in FEES}
    for counts in product(range(5), repeat=3):
        for noise in VARIANCES:
            values = evaluate(counts, noise)
            for fee in FEES:
                rows[fee].append(compare(counts, noise, values, fee))
    return {
        "action_order": NAMES,
        "tolerance": TOL,
        "different_case_columns": [
            "counts",
            "noise_variance",
            "sign_indices",
            "mse_indices",
            "sign_net_loss",
        ],
        "by_fee": {str(fee): report(group) for fee, group in rows.items()},
        "note": "Zero-based action indices. Sign net is the expected sum of two correct answers minus one fee. Loss uses the first MSE-optimal action. Within-tolerance sign differences count as zero.",
    }


if __name__ == "__main__":
    print(json.dumps(audit(), sort_keys=True, allow_nan=False, separators=(",", ":")))
