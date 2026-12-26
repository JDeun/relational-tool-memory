"""VANG: maximize correct OR decisions at a fixed collateral edit budget."""

import json
from collections import defaultdict
from fractions import Fraction as Q

import rtm_repair_memodaydory_outhaul as o


def gain(y, v):
    # With the old XOR decision equal to zero, changing to one helps every
    # latent command except 00. Reverse the roles when the old decision is one.
    improve = sum(v[1:]) - v[0]
    return improve if y in (0, 3) else -improve


def maximize(cells):
    lines = {}
    groups = defaultdict(list)
    for obs, masses in cells.items():
        g = gain(obs[0], masses)
        _, cost = o.terms(masses)
        lines[obs] = g, cost
        if g > 0:
            groups[g / cost].append(obs)
    spare = o.LIMIT
    edits = {}
    for slope in sorted(groups, reverse=True):
        keys = groups[slope]
        cost = sum(lines[k][1] for k in keys)
        p = min(Q(1), spare / cost)
        for k in keys:
            edits[k] = p
        spare -= p * cost
    result = o.evaluate(cells, edits)
    bound = min(
        z * o.LIMIT + sum(max(Q(0), g - z * cost) for g, cost in lines.values())
        for z in (Q(0), *groups)
    )
    if result["revised"] - result["initial"] != bound or not result["withinBudget"]:
        raise ArithmeticError("Accuracy and LP certificate disagree")
    result["advantageOverChangeObjective"] = (
        result["revised"] - o.optimize(cells)["revised"]
    )
    if result["advantageOverChangeObjective"] < 0:
        raise ArithmeticError("Dominated by a feasible rule")
    return result


def report():
    table = {}
    for rho in (Q(i, 4) for i in range(5)):
        rows = {
            rule: maximize(o.observations(rho, rule))
            for rule in ("single", "select", "always")
        }
        if (
            not rows["always"]["revised"]
            >= rows["select"]["revised"]
            >= rows["single"]["revised"]
        ):
            raise ArithmeticError("More information cannot lower optimal accuracy")
        table[str(rho)] = rows
    return table


if __name__ == "__main__":
    print(json.dumps(report(), indent=2, sort_keys=True, default=str))
