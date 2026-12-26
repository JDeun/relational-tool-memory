"""WILLET. Exact asymmetric channel choice, symmetry loss and probe value."""

import json
from fractions import Fraction as Q
from itertools import product
from math import comb

FEE = Q(1, 128)
RELIABILITY = (Q(5, 8), Q(3, 4), Q(7, 8))
PRIORS = (Q(1, 8), Q(1, 4), Q(1, 2), Q(3, 4), Q(7, 8))
MAJORITY = "BBBAAA"
RULES = tuple(
    "".join(left) + "".join("B" if c == "A" else "A" for c in reversed(left))
    for left in product("AB", repeat=3)
)


def mass(u, v, prior, k):
    """P(hidden channel, k reports for A). v is P(report B | hidden B)."""
    return (
        prior * comb(5, k) * u**k * (1 - u) ** (5 - k),
        (1 - prior) * comb(5, k) * (1 - v) ** k * v ** (5 - k),
    )


def choose(a, b):
    return "A" if a >= b else "B"


def interval(u, v, fee):
    # Both possible switches must beat the fee. A tie means no probe.
    return (1 - v + fee) / (1 + u - v), (v - fee) / (1 - u + v)


def probe(a, b, u, v, fee=FEE):
    yes = (a * u, b * (1 - v))
    no = (a * (1 - u), b * v)
    payoff = max(yes) + max(no) - max(a, b)
    q = a / (a + b)
    paid = payoff > fee * (a + b)
    lo, hi = interval(u, v, fee)
    if paid != (lo < q < hi):
        raise ArithmeticError("posterior threshold disagrees with branch payoffs")
    return {
        "posterior_A": q,
        "unpaid": choose(a, b),
        "after_A": choose(*yes),
        "after_B": choose(*no),
        "gross_value_on_conflict": payoff / (a + b),
        "request_on_conflict": paid,
    }


def symmetric(rows):
    def value(rule):
        return sum(row[int(c == "B")] for row, c in zip(rows, rule, strict=True))

    scores = {rule: value(rule) for rule in RULES}
    best = max(scores, key=scores.get)
    # A single binary choice for each complementary pair gives a tight bound.
    bound = sum(
        max(rows[k][0] + rows[5 - k][1], rows[k][1] + rows[5 - k][0]) for k in range(3)
    )
    if scores[best] != bound:
        raise ArithmeticError("inconsistent symmetry bound")
    return best, {rule: (1 + hit) / 2 for rule, hit in scores.items()}


def environment(u, v, prior):
    rows = [mass(u, v, prior, k) for k in range(6)]
    if sum(a + b for a, b in rows) != 1:
        raise ArithmeticError("incomplete history masses")
    sym, scores = symmetric(rows)
    policy = [probe(a, b, u, v) for a, b in rows]
    names = ("asymmetric", "majority", "symmetric", "optional")
    hits = dict.fromkeys(names, Q(0))
    requests = fixes = losses = Q(0)
    for k, ((a, b), d) in enumerate(zip(rows, policy, strict=True)):
        for x, y in product((-1, 1), repeat=2):
            signals = {"A": x, "B": y}
            paid = x != y and d["request_on_conflict"]
            requests += paid * (a + b) / 4
            for hidden, joint, report_a in (("A", a, u), ("B", b, 1 - v)):
                truth = signals[hidden]
                old = signals[d["unpaid"]] == truth
                hits["asymmetric"] += old * joint / 4
                hits["majority"] += (signals[MAJORITY[k]] == truth) * joint / 4
                hits["symmetric"] += (signals[sym[k]] == truth) * joint / 4
                if not paid:
                    hits["optional"] += old * joint / 4
                    continue
                for key, p in (("after_A", report_a), ("after_B", 1 - report_a)):
                    m = joint * p / 4
                    new = signals[d[key]] == truth
                    hits["optional"] += new * m
                    fixes += (new and not old) * m
                    losses += (old and not new) * m
    cost = requests * FEE
    net = hits["optional"] - cost
    gain = net - hits["asymmetric"]

    # Direct enumeration of all four post-probe response functions.
    def direct(a, b):
        informed = max(
            (a * u, b * (1 - v))[i] + (a * (1 - u), b * v)[j]
            for i, j in product(range(2), repeat=2)
        )
        return max(a, b, informed - (a + b) * FEE)

    if not (
        hits["asymmetric"] == (1 + sum(max(row) for row in rows)) / 2
        and hits["symmetric"] == scores[sym]
        and hits["majority"] == scores[MAJORITY]
        and net == (1 + sum(direct(*row) for row in rows)) / 2
        and gain == fixes - losses - cost
        and gain >= 0
    ):
        raise ArithmeticError("joint outcomes disagree with direct optimization")
    return {
        "u": u,
        "v": v,
        "prior_A": prior,
        "mass_A_B": rows,
        "policy_by_k": policy,
        "probe_interval_open": interval(u, v, FEE),
        "probe_k": [i for i, d in enumerate(policy) if d["request_on_conflict"]],
        "best_symmetric": sym,
        "symmetric_hit": scores,
        "hit": hits,
        "symmetry_loss": hits["asymmetric"] - hits["symmetric"],
        "requests": requests,
        "cost": cost,
        "fixes": fixes,
        "losses": losses,
        "optional_net": net,
        "net_gain": gain,
    }


def summarize(rows):
    n = len(rows)

    def mean(key):
        return sum(row[key] for row in rows) / n

    return {
        "environments": n,
        "majority_best_symmetric": sum(r["best_symmetric"] == MAJORITY for r in rows),
        "symmetry_strict_loss": sum(r["symmetry_loss"] > 0 for r in rows),
        "positive_net_gain": sum(r["net_gain"] > 0 for r in rows),
        "probe_environments_by_k": [
            sum(i in r["probe_k"] for r in rows) for i in range(6)
        ],
        "mean_hit": {k: sum(r["hit"][k] for r in rows) / n for k in rows[0]["hit"]},
        "mean_symmetry_loss": mean("symmetry_loss"),
        "mean_requests": mean("requests"),
        "mean_optional_net": mean("optional_net"),
        "mean_net_gain": mean("net_gain"),
        "max_symmetry_loss": max(r["symmetry_loss"] for r in rows),
        "max_net_gain": max(r["net_gain"] for r in rows),
    }


def main():
    rows = [environment(*args) for args in product(RELIABILITY, RELIABILITY, PRIORS)]
    return {
        "fee": FEE,
        "scope": "A single answer serves both questions. Hit is both individual and joint accuracy. The probe fee is paid once on requested conflicts only.",
        "index": "k counts reports for A out of five. u and v are the correct-report rates given A and B respectively.",
        "summary": summarize(rows),
        "by_prior": {
            str(p): summarize([r for r in rows if r["prior_A"] == p]) for p in PRIORS
        },
        "rows": rows,
    }


if __name__ == "__main__":
    print(json.dumps(main(), sort_keys=True, indent=2, default=str))
