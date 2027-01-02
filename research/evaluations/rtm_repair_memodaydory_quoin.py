"""QUOIN. Does the cost of forgetting survive independent input channels?"""

import json
from collections import defaultdict
from fractions import Fraction as F
from itertools import product

import rtm_repair_memodaydory_towline as t

LEVELS = (0, 8, 4, 2)
AUX = ("none", "q11", "first", "full")


def encode(y, mass, bits):
    if bits == 0:
        return y[:-1]
    return tuple((2 * x * ((1 << bits) - 1) + mass) // (2 * mass) for x in y[:-1])


def independent(a, b):
    return ((16 - a) * (16 - b), (16 - a) * b, a * (16 - b), a * b)


def slope(rows, modes):
    # First marginal of a joint answer is the sum over 10 and 11.
    y = (
        rows[1]
        if len(modes) == 1
        else [a + b for a, b in zip(rows[2], rows[3], strict=True)]
    )
    out = [y[1] - y[0], y[3] - y[2]]
    if out[0] * out[1] <= 0:
        raise ArithmeticError("Zero or sign-changing slope")
    return out


def policy(inputs, keys, mass):
    groups = defaultdict(list)
    for i, key in enumerate(keys):
        groups[key].append(i)
    gross = [t.returns(w)[0] for w in inputs]
    best = choice = pooled = mixed = checks = 0
    for ids in groups.values():
        if len(ids) > 1:
            mixed += len(ids)
        combined = [
            tuple(map(sum, zip(*z, strict=True)))
            for z in zip(*(inputs[i] for i in ids), strict=True)
        ]
        values, answers = t.returns(combined)
        score, opts = t.choices(values, mass * len(ids))
        pick = opts[0]
        checks += len(ids) * int(pick != 0)
        first = max(0, 2 * pick - 1)
        realized = 0
        for i in ids:
            best += t.choices(gross[i], mass)[0]
            choice += gross[i][pick] - mass * int(pick != 0)
            realized += sum(
                t.payoff(inputs[i][first + j], a) for j, a in enumerate(answers[pick])
            ) - mass * int(pick != 0)
        if realized != score:
            raise ArithmeticError("Grouped optimum")
        pooled += score
    if not best >= choice >= pooled:
        raise ArithmeticError("Negative regret")
    return [len(groups), mixed, checks, best, best - choice, choice - pooled]


def evaluate(modes, rho, values):
    pairs = list(product(values, repeat=2))
    q = [independent(a, b) for a, b in pairs]
    totals = {(bits, tag): [0] * 6 for bits in LEVELS for tag in AUX}
    slopes = {}
    count = unit = 0
    for s in product((0, 1), repeat=len(modes)):
        pi = t.b.posterior(s)
        before, probes = t.b.matrices(modes, s, rho, pi)
        slopes["".join(map(str, s))] = [
            str(F(z, 8 * sum(pi))) for z in slope(before, modes)
        ]
        rows = [before, *[r for pair in probes.values() for r in pair]]
        inputs = [tuple(t.b.apply(r, u) for r in rows) for u in q]
        mass = 256 * 8 * sum(pi)
        count += len(q)
        unit += 32 * mass * len(q)
        extras = {
            "none": [None] * len(q),
            "first": [a for a, _ in pairs],
            "q11": [u[3] for u in q],
            "full": q,
        }
        for bits in LEVELS:
            code = [encode(w[0], mass, bits) for w in inputs]
            for key, aux in extras.items():
                stats = policy(inputs, zip(code, aux, strict=True), mass)
                total = totals[bits, key]
                for i, z in enumerate(stats):
                    total[i] += z
    result = {}
    for (bits, key), (ng, mixed, asked, best, first, last) in totals.items():
        if (key == "full" or (not bits and key == "first")) and (
            ng != count or first + last
        ):
            raise ArithmeticError("Expected perfect retention")
        base = totals[bits, "none"]
        if not best == base[3] or first + last > base[4] + base[5]:
            raise ArithmeticError("Additional information harmed the optimum")
        result.setdefault(bits, {})[key] = {
            "classes": ng,
            "mixed": mixed,
            "checks": asked,
            "selectionLoss": str(F(first, unit)),
            "terminalLoss": str(F(last, unit)),
            "loss": str(F(first + last, unit)),
            "net": str(F(best - first - last, unit)),
        }
    return {
        "request": "joint" if len(modes) == 2 else "single" + str(modes[0]),
        "rho": str(F(rho, 2)),
        "cases": count,
        "perSignal": len(q),
        "slopes": slopes,
        "results": result,
    }


def run():
    return {
        "cost": "1/32",
        "rows": [
            evaluate(modes, rho, values)
            for values in ((4, 12), range(1, 16))
            for modes in ((0,), (1,), (0, 1))
            for rho in range(3)
        ],
    }


if __name__ == "__main__":
    print(json.dumps(run(), sort_keys=True, separators=(",", ":")))
