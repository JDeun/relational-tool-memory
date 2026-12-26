"""DRIFTWOOD. Exact plans without history, under unknown tool environments."""

import json
from fractions import Fraction as Q
from itertools import product
from math import lcm

import rtm_repair_memodaydory_davis as d

COST = d.ep.COST
ENVIRONMENTS = tuple(product(d.NOISE, d.EDGE))
SIGMA = (-1, 0, 1)
SIGNS = (1, -1)
# A length-one plan skips verification. Otherwise branches are D=+1, D=-1.
RULES = {"F": ("Z 1/0", "Z 0/1"), "joint": ("E 00/01",)}


def plus(noise, sigma):
    """At p=1/2, the probability of D=+1 is that of no error."""
    polarity = Q(1 - sigma, 2)
    return (1 - polarity) * (1 - noise) + polarity * noise


def closed(noise, edge, kind):
    r = 1 - 2 * noise
    if kind == "F":
        # E[X2 Y1 | sigma] = -9 edge sigma r / 32. The independent
        # verification has E[D | sigma] = sigma r, and E[sigma^2]=2/3.
        g = Q(9, 16) * edge * r**2
        return Q(1, 2) + g / 6 - 2 * COST
    if kind == "joint":
        # E[X2 Y2 R1] = r^2. After averaging sigma, J=(1+r^2)/4.
        return Q(3, 8) + r**2 / 8 - COST
    raise ValueError("unknown request")


def world(law, kind):
    """Integrate all stop and one-check policies within a single world."""
    bins = d.histogram(law)
    scale = lcm(*(p.denominator for p in bins))
    m = d.mix([int(p * scale) for p in bins], d.ROWS)
    result = {}
    for name in d.labels(kind):
        row = tuple(Q(x, 128 * scale) for x in d.scores(kind, name, m))
        if row[-1] != d.events(law, kind, name):
            raise ArithmeticError("one-check payoff")
        result[name] = row
    return result


def conditional(noise, edge, kind):
    """Integrate sigma after a single center-tool observation, no past tools."""
    scores = [world(d.ep.law(noise, edge, s), kind) for s in SIGMA]
    out = {}
    for sign in SIGNS:
        p = [plus(noise, s) for s in SIGMA]
        weights = [Q(2, 3) * (x if sign == 1 else 1 - x) for x in p]
        if sum(weights) != 1:
            raise ArithmeticError("D is not balanced")
        out[sign] = {
            name: d.mix(weights, [row[name] for row in scores]) for name in scores[0]
        }
    return out


def average(rows):
    rows = list(rows)
    return tuple(sum(items) / len(rows) for items in zip(*rows, strict=True))


def pay(plan, env):
    """Charge verification once in addition to the natural observation cost."""
    if len(plan) not in (1, 2):
        raise ValueError("invalid plan")
    branches = plan * 2 if len(plan) == 1 else plan
    row = average(env[s][name] for s, name in zip(SIGNS, branches, strict=True))
    h, j, natural, value = row
    verify = int(len(plan) == 2)
    return h, j, natural, verify, value - COST * verify


def choose(tables):
    """D is balanced in every environment. Seeing it does not reweight them."""
    names = list(tables[0][1])
    free = (max(names, key=lambda a: sum(pay((a,), t)[-1] for t in tables)),)
    forced = tuple(
        max(names, key=lambda a: sum(t[s][a][-1] for t in tables)) for s in SIGNS
    )
    delta = sum(pay(forced, t)[-1] - pay(free, t)[-1] for t in tables) / len(tables)
    return {
        "without": free,
        "mandatory": forced,
        "selective": forced if delta > 0 else free,
        "mandatory_minus_without": delta,
    }


def evaluate(plan, env):
    h, j, natural, verify, value = pay(plan, env)
    if value != (h + j) / 2 - COST * (natural + verify):
        raise ArithmeticError("cost mismatch")
    return {"H": h, "J": j, "natural": natural, "verification": verify, "net": value}


def study_kind(kind):
    tables = [conditional(e, w, kind) for e, w in ENVIRONMENTS]
    all_plan = choose(tables)
    rule = RULES[kind]
    rows = []
    for i, (noise, edge) in enumerate(ENVIRONMENTS):
        test = tables[i]
        loo = choose(tables[:i] + tables[i + 1 :])
        known = choose([test])
        exact = closed(noise, edge, kind)
        if pay(rule, test)[-1] != exact:
            raise ArithmeticError("closed rule")
        row = {
            "environment": i,
            "noise": noise,
            "edge_mass": edge,
            "fit14": loo,
            "fit1": known,
            "rule": evaluate(rule, test),
        }
        for key, plan in (("test14", loo), ("test15", all_plan), ("test1", known)):
            values = {
                k: evaluate(plan[k], test)
                for k in ("without", "mandatory", "selective")
            }
            row[key] = {
                **values,
                "mandatory_minus_without": values["mandatory"]["net"]
                - values["without"]["net"],
                "selective_minus_rule": values["selective"]["net"] - exact,
            }
        if row["test1"]["selective_minus_rule"] < 0:
            raise ArithmeticError("known environment optimum")
        rows.append(row)
    return {
        "kind": kind,
        "rule": rule,
        "fit15": all_plan,
        "matches15": all_plan["selective"] == rule,
        "matches14": sum(r["fit14"]["selective"] == rule for r in rows),
        "matches1": sum(r["fit1"]["selective"] == rule for r in rows),
        "mean_rule_net": sum(r["rule"]["net"] for r in rows) / len(rows),
        "mean_selective_net": {
            key: sum(r[key]["selective"]["net"] for r in rows) / len(rows)
            for key in ("test14", "test15", "test1")
        },
        "environments": rows,
    }


def study():
    return {
        "study": "DRIFTWOOD",
        "history": 0,
        "plan_order": "One entry skips verification. Two entries are D=+1 then D=-1.",
        "scope": "14 excludes the evaluated environment. 15 includes all. 1 knows only the environment. Each integrates three equiprobable sigma values.",
        "rows": [study_kind(k) for k in RULES],
    }


if __name__ == "__main__":
    print(json.dumps(study(), default=str, sort_keys=True))
