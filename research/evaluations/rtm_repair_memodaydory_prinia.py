"""PRINIA. Compare the value of higher even moments for one future check."""

import json
from fractions import Fraction as Q
from math import comb

COST = Q(1, 64)
FIXED = ((-Q(1, 2), Q(1, 2)), (Q(1, 2), Q(1, 2)))
SPREAD = ((-Q(3, 4), Q(2, 9)), (Q(0), Q(5, 9)), (Q(3, 4), Q(2, 9)))
MIXED = tuple((t, p / 2) for t, p in FIXED + SPREAD)
LAWS = {"fixed": FIXED, "spread": SPREAD, "mixed": MIXED}
PRIORS = tuple(Q(i, 32) for i in range(1, 32))


def direct(law, n, k):
    """Integrate both reliability signs before conditioning on the count."""
    terms = [(t, p * ((1 + t) / 2) ** k * ((1 - t) / 2) ** (n - k)) for t, p in law]
    mass = sum(w for _, w in terms)
    return comb(n, k) * mass, sum(t * w for t, w in terms) / mass


def moments(law, limit):
    return {j: sum(p * t**j for t, p in law) for j in range(0, limit + 1, 2)}


def reconstruct(m0, m2, m4, limit):
    # X=t^2 lies on 0, 1/4 and 9/16, so X(X-1/4)(X-9/16)=0.
    result = {0: m0, 2: m2, 4: m4}
    for j in range(6, limit + 1, 2):
        result[j] = Q(13, 16) * result[j - 2] - Q(9, 64) * result[j - 4]
    return {j: x for j, x in result.items() if j <= limit}


def terms(n, k):
    """Coefficients of (1+t)^k (1-t)^(n-k)."""
    coeff = [0] * (n + 1)
    for a in range(k + 1):
        for b in range(n - k + 1):
            coeff[a + b] += comb(k, a) * comb(n - k, b) * (-1) ** b
    return tuple(coeff)


def polynomial(m, coeff, k):
    n = len(coeff) - 1
    mass = sum(c * m[j] for j, c in enumerate(coeff) if c and j % 2 == 0)
    signed = sum((c * m[j + 1] for j, c in enumerate(coeff) if c and j % 2), Q(0))
    return mass * comb(n, k) / 2**n, signed / mass


def joint(q, t):
    """Rows are responses 0 and 1, columns are the true sources A and B."""
    good = (1 + t) / 2
    return (((1 - q) * good, q * (1 - good)), ((1 - q) * (1 - good), q * good))


def plan(q, t):
    rows = joint(q, t)
    skip = int(q > Q(1, 2))
    if sum(map(max, rows)) - COST <= max(q, 1 - q):
        return False, (skip, skip)
    return True, tuple(int(b > a) for a, b in rows)


def score(rows, choice):
    buy, answers = choice
    hits = sum(row[x] for row, x in zip(rows, answers, strict=True))
    return hits, hits - COST * buy


def compare(q, truth, known, other):
    rows = joint(q, truth)
    h, v = score(rows, known)
    w, z = score(rows, other)
    if z > v:
        raise ArithmeticError("misspecified decision exceeded truth-aware decision")
    change = sum(
        sum(row) for row, a, b in zip(rows, known[1], other[1], strict=True) if a != b
    )
    return {
        "hits": h,
        "otherHits": w,
        "net": v,
        "otherNet": z,
        "loss": v - z,
        "buy": int(known[0]),
        "otherBuy": int(other[0]),
        "checkDifference": int(known[0] != other[0]),
        "answerDifference": change,
    }


def study():
    m = {name: moments(law, 10) for name, law in LAWS.items()}
    mixed = m["mixed"]
    restored = reconstruct(mixed[0], mixed[2], mixed[4], 10)
    if restored != mixed or m["fixed"][2] != m["spread"][2]:
        raise ArithmeticError("moment reconstruction failed")
    m["mixed"] = restored
    first = {}
    rows = []
    by_length = []
    verified = 0
    for n in range(11):
        totals = {"fixed": {}, "spread": {}}
        masses = dict.fromkeys(LAWS, Q(0))
        different = 0
        for k in range(n + 1):
            coeff = terms(n, k)
            orders = sorted({i + (i % 2) for i, c in enumerate(coeff) if c})
            values = {}
            for name, law in LAWS.items():
                exact = direct(law, n, k)
                if polynomial(m[name], coeff, k) != exact:
                    raise ArithmeticError("history mass or posterior disagrees")
                masses[name] += exact[0]
                values[name] = exact
                verified += 1
            point = {
                "n": n,
                "correct": k,
                "orders": orders,
                "mass": {key: v[0] for key, v in values.items()},
                "t": {key: v[1] for key, v in values.items()},
            }
            for key in ("t", "mass"):
                if point[key]["fixed"] != point[key]["spread"]:
                    first.setdefault(key, point)
            plans = []
            for q in PRIORS:
                known = {key: plan(q, values[key][1]) for key in totals}
                if known["fixed"] != known["spread"]:
                    plans.append(q)
                    first.setdefault("plan", {**point, "q": q, "choices": known})
                    different += 1
                for key, alt in (("fixed", "spread"), ("spread", "fixed")):
                    prob, t = values[key]
                    result = compare(q, t, known[key], known[alt])
                    for metric, value in result.items():
                        totals[key][metric] = totals[key].get(
                            metric, Q(0)
                        ) + prob * value / len(PRIORS)
            rows.append({**point, "differentPriors": plans})
        if any(x != 1 for x in masses.values()):
            raise ArithmeticError("count distribution not normalized")
        by_length.append({"n": n, "differentPlans": different, "truth": totals})
    return {
        "summary": {
            "checked": verified,
            "first": first,
            "anyDifferentPlan": "plan" in first,
            "differentPlans": sum(r["differentPlans"] for r in by_length),
            "restoredMixedMoments": restored,
            "lossByTruth": {
                name: [r["truth"][name]["loss"] for r in by_length]
                for name in ("fixed", "spread")
            },
        },
        "byLength": by_length,
        "rows": rows,
        "note": "Mass is the probability of the count, not a single sequence. Choices are [buy, answers for responses 0 and 1]. On skip the constant answer is repeated. Differences and loss use the actual history law and 31 equally weighted priors. Losses are ordered by n=0 through 10.",
    }


if __name__ == "__main__":
    print(json.dumps(study(), default=str, sort_keys=True, separators=(",", ":")))
