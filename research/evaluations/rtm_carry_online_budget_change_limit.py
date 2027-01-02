"""R5316. Bound the minimum margin of a common evidence table on archived data."""

import json
from fractions import Fraction as Q

import numpy as np
import rtm_carry_online_budget_agreement_bound as solver
import rtm_carry_online_budget_change_factor as factor

REG = "be7dd33236a2eac3a7010eeb6899f2e91f723be3"
LOCK = "c2141b8904f91f2a0fd0a7a8d93b71b0a06a2ad248daeac4cb29aa421a0fd6ee"
EPS = Q(1, 10**12)


def coefficients(row, target, cells):
    if len(row) != 145 or cells not in (24, 72):
        raise ValueError("Expected fixed gain and 72 pairs of coefficients")
    c = Q(row[0]) - Q(target)
    a = list(map(Q, row[1:73]))
    b = list(map(Q, row[73:]))
    if min(a) < 0:
        raise ValueError("Negative square moment")
    step = 72 // cells
    return (
        [c]
        + [2 * sum(b[i : i + step]) for i in range(0, 72, step)]
        + [-sum(a[i : i + step]) for i in range(0, 72, step)]
    )


def exact_bounds(system, table, dual, *, contrasts=False):
    t = list(map(Q, table))
    if (
        not t
        or min(t) < 0
        or max(t) > 1
        or any(len(row) != 1 + 2 * len(t) for row in system.values())
    ):
        raise ValueError("Invalid table")
    if (
        not dual
        or not set(dual) <= set(system)
        or min(dual.values()) < 0
        or not sum(dual.values()) > 0
    ):
        raise ValueError("Invalid dual")
    s = sum(map(Q, dual.values()))
    weights = {k: Q(v) / s for k, v in dual.items()}
    assert sum(weights.values()) == 1
    coeff = [Q(0)] * (1 + 2 * len(t))
    values = {}
    for name, row in system.items():
        term = row[0]
        for i, x in enumerate(t):
            term += x * (row[1 + i] + x * row[1 + len(t) + i])
        values[name] = term
        if name in weights:
            for j, val in enumerate(row):
                coeff[j] += weights[name] * val
    lower = min(values.values())
    upper = coeff[0]
    for b, a in zip(coeff[1 : 1 + len(t)], coeff[1 + len(t) :], strict=True):
        if a > 0 and not contrasts:
            raise ValueError("Expected concavity")
        opts = [Q(0), a + b]
        if a < 0 and 0 < b < -2 * a:
            opts.append(-b * b / (4 * a))
        upper += max(opts)
    if lower > upper:
        raise ArithmeticError("Inconsistent witnesses")
    return lower, upper, min(values, key=values.get)


def decide(system, *, contrasts=False):
    candidate = solver.solve(
        {name: np.array(row, dtype=float) for name, row in system.items()}
    )
    lo, hi, active = exact_bounds(
        system, candidate["table"], candidate["dual"], contrasts=contrasts
    )
    assert (
        max(abs(float(lo) - candidate["lower"]), abs(float(hi) - candidate["upper"]))
        < 1e-12
    )
    decision = "impossible" if hi < -EPS else "possible" if lo > EPS else "open"
    return {
        **candidate,
        "active": active,
        "lower": float(lo),
        "upper": float(hi),
        "decision": decision,
    }


def build(doc, ref, arms, cells, rule, env=None):
    system = {}
    for key, r in doc["results"].items():
        if env is not None and key.split("/")[0] != env:
            continue
        blocks = ref["blocks"][key]
        assert len(blocks) == 16
        for j in arms:
            for i, rate in enumerate(doc["rates"]):
                for u, window in enumerate(doc["windows"]):
                    row = r["stats"][u][i][j]
                    target = Q(0)
                    if window == "all":
                        target = Q(row[0])
                        if rule == "best":
                            best = max(
                                sum(Q(v[i][j][k]) for v in blocks) / 16
                                for k in range(1, 14)
                            )
                            target = max(target, best)
                    name = f"{doc['arms'][j]}/{key}/{rate}/{window}"
                    system[name] = coefficients(row, target, cells)
    assert len(system) == len(arms) * (24 if env else 48)
    return system


def report(
    path=factor.f.ROOT / "rtm-autoresearch-5315-change-factor.json",
    base=factor.f.ROOT / "rtm-autoresearch-5314-change-trust.json",
):
    assert factor.f.pred.sha(path) == LOCK
    doc = json.loads(path.read_text())
    assert factor.f.pred.sha(base) == doc["source"] == factor.LOCK
    ref = json.loads(base.read_text())
    assert len(ref["methods"]) == 14 and ref["methods"][-1] == "F"
    results = {}
    for name, arms in zip([*doc["arms"], "both"], [(0,), (1,), (0, 1)], strict=True):
        for rule in ("fixed", "best"):
            for cells in (24, 72):
                system = build(doc, ref, arms, cells, rule)
                key = f"{name}/{rule}/{cells}"
                results[key] = decide(system)
                if cells == 72 and results[key]["decision"] == "impossible":
                    for env in doc["env"]:
                        results[key + "/" + env] = decide(
                            build(doc, ref, arms, cells, rule, env)
                        )
    return {
        "run": 5316,
        "registration": REG,
        "sources": [LOCK, factor.LOCK],
        "exploratory": True,
        "hindsight": True,
        "tolerance": float(EPS),
        "results": results,
    }


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Assertions required")
    print(json.dumps(report(), sort_keys=True, allow_nan=False))
