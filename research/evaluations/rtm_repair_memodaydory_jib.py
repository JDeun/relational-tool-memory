"""JIB: finite calibration before correcting an XOR rule to OR.

Exact binomial integration. Only Y=11 can trigger a probe and an edit.
No calibration commands, posteriors, or targets are taken from a model.
"""

import json
from fractions import Fraction as Q
from math import comb

import rtm_repair_memodaydory_outhaul as o
from rtm_repair_memodaydory_vang import gain

GRID = tuple(Q(i, 4) for i in range(5))
ALPHA = Q(1, 20)
FIXED = {(3, 3): Q(16, 25), (3, 1): Q(328, 425), (3, 2): Q(328, 425), (3, 0): Q(0)}
METRICS = ("changeOther", "change11", "corrected", "lost", "revised", "calls")


def disagreement(rho):
    # With independent noise the two readings agree on a bit when both
    # are correct or both wrong. Both bits must agree for the pair to match.
    same_bit = Q(7, 8) ** 2 + Q(1, 8) ** 2
    return (1 - rho) * (1 - same_bit**2)


def binomial(n, p):
    if n < 1 or not 0 <= p <= 1:
        raise ValueError("Invalid calibration channel")
    return tuple(comb(n, k) * p**k * (1 - p) ** (n - k) for k in range(n + 1))


def survival(masses):
    # Inclusive tail at observed k. The last entry is P(K >= n+1).
    out = [Q(0)] * (len(masses) + 1)
    for k in reversed(range(len(masses))):
        out[k] = out[k + 1] + masses[k]
    if out[0] != 1:
        raise ArithmeticError("Invalid count distribution")
    return out


def point(n, k):
    if not 0 <= k <= n or n < 1:
        raise ValueError("Impossible disagreement count")
    raw = 1 - Q(k, n) / disagreement(0)
    clipped = max(Q(0), min(Q(1), raw))
    return min(GRID, key=lambda rho: (abs(rho - clipped), -rho))


def upper(tails, k):
    return max((rho for rho, v in tails.items() if v[k] > ALPHA), default=Q(0))


def choose(rho):
    """Build the policy at the fitted grid point, never at the scoring truth."""
    cells = o.observations(rho, "select")
    items = {}
    for obs, v in cells.items():
        if obs[0] == 3:
            items[obs] = gain(3, v), o.terms(v)[1]
    groups = {}
    for obs, (g, c) in items.items():
        if g > 0:
            groups.setdefault(g / c, []).append(obs)
    if rho == 1:
        # The off-diagonal actions matter when the estimate is wrong.
        policy = FIXED.copy()
    else:
        policy = {}
        budget = o.LIMIT
        for slope in sorted(groups, reverse=True):
            block = groups[slope]
            cost = sum(items[obs][1] for obs in block)
            p = min(Q(1), budget / cost)
            for obs in block:
                policy[obs] = p
            budget -= p * cost
    bound = min(
        z * o.LIMIT + sum(max(Q(0), g - z * c) for g, c in items.values())
        for z in (Q(0), *groups)
    )
    score = o.evaluate(cells, policy)
    if not score["withinBudget"] or score["revised"] - score["initial"] != bound:
        raise ArithmeticError("Uncertified conditional edit")
    return policy


def average(weights, truth, rates):
    """Over calibration samples, not a binomial tail of test-set edits."""
    if sum(weights.values()) != 1:
        raise ArithmeticError("Calibration mass lost")
    row = {key: sum(w * rates[r][key] for r, w in weights.items()) for key in METRICS}
    row.update(
        breach=sum(
            (w for r, w in weights.items() if not rates[r]["withinBudget"]), Q(0)
        ),
        underestimate=sum((w for r, w in weights.items() if r < truth), Q(0)),
        meanWithinBudget=row["changeOther"] <= o.LIMIT,
        meanNet=row["corrected"] - row["lost"],
    )
    if row["revised"] != rates[truth]["initial"] + row["meanNet"]:
        raise ArithmeticError("Lost or double-counted changes")
    return row


def interval_report(n, performance):
    mass = {rho: binomial(n, disagreement(rho)) for rho in GRID}
    tails = {rho: survival(v) for rho, v in mass.items()}
    choices = {
        "point": [point(n, k) for k in range(n + 1)],
        "upper": [upper(tails, k) for k in range(n + 1)],
    }
    rows = {}
    for rho in GRID:
        tail = tails[rho]
        cutoff = next(k for k, p in enumerate(tail) if p <= ALPHA)
        record = {
            "firstRejectedK": cutoff,
            "tail": tail[cutoff],
            "precedingTail": tail[cutoff - 1],
        }
        for name, estimates in choices.items():
            weights = dict.fromkeys(GRID, Q(0))
            for p, r in zip(mass[rho], estimates, strict=True):
                weights[r] += p
            record[name] = average(weights, rho, performance[rho])
        if not record["upper"]["breach"] <= record["upper"]["underestimate"] <= ALPHA:
            raise ArithmeticError("Upper-bound control failed")
        rows[str(rho)] = record
    return {"calibrationReads": 2 * n, "byCopyRate": rows}


def report():
    single = o.optimize(o.observations(Q(0), "single"))
    if single["revised"] != Q(1273, 1600):
        raise ArithmeticError("Single-read baseline")
    policies = {r: choose(r) for r in GRID}
    rates = {}
    reference = {}
    for r in GRID:
        cells = o.observations(r, "select")
        discord = sum(
            sum(v) for (y, z), v in o.observations(r, "always").items() if y != z
        )
        if discord != disagreement(r) or discord != Q(399, 1024) * (1 - r):
            raise ArithmeticError("Wrong calibration experiment")
        rates[r] = {fit: o.evaluate(cells, policy) for fit, policy in policies.items()}
        fixed = o.evaluate(cells, FIXED)
        if fixed["changeOther"] != o.LIMIT or fixed["revised"] != single["revised"] + Q(
            49, 6800
        ) * (1 - r):
            raise ArithmeticError("Fixed policy failed")
        reference[str(r)] = {
            "disagreement": discord,
            "fixed": fixed,
            "known": rates[r][r],
        }
    panels = {str(n): interval_report(n, rates) for n in (8, 32, 128)}
    extremes = {}
    for name in ("point", "upper"):
        rows = [
            (row[name], n, r)
            for n, data in panels.items()
            for r, row in data["byCopyRate"].items()
        ]
        worst = {}
        for key in ("breach", "changeOther"):
            maximum = max(v[key] for v, _, _ in rows)
            worst[key] = {
                "maximum": maximum,
                "cases": [[int(n), r] for v, n, r in rows if v[key] == maximum],
            }
        extremes[name] = worst
    return {
        "singleRead": single,
        "reference": reference,
        "byCalibrationSize": panels,
        "worst": extremes,
        "pointCounterexample": extremes["point"]["breach"]["maximum"] > ALPHA,
        "upperCertifiedOnGrid": extremes["upper"]["breach"]["maximum"] <= ALPHA,
        "units": "Probabilities, 12 significant digits for display. Exact fractions for decisions. Calls are extra reads per new case.",
    }


if __name__ == "__main__":
    print(
        json.dumps(
            report(),
            sort_keys=True,
            indent=2,
            default=lambda x: float(format(x, ".12g")),
        )
    )
