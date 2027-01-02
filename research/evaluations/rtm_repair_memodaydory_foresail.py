"""FORESAIL. Exact counterfactual correction under differing display confidence."""

import json
from fractions import Fraction
from itertools import product

import rtm_repair_memodaydory_bitt as b
import rtm_repair_memodaydory_marline as m
import rtm_repair_memodaydory_towline as t


def swap(path):
    record = path[1]
    return (path[0], str(1 - int(record[0])) + record[1:], *path[2:])


def input_law(orient, den, weight):
    # Post-edit display probabilities are weight/den or its complement.
    d = [weight, den - weight]
    mass = [d[(u ^ orient) >> 1] * d[(u ^ orient) & 1] for u in range(4)]
    laws = []
    for g, errors in enumerate(((9, 3, 3, 1), (12, 0, 0, 4))):
        laws.append(
            tuple(
                sum(mass[u] * errors[u ^ i ^ (g * 2)] for u in range(4))
                for i in range(4)
            )
        )
    return laws


def branches(pi, modes, s, rho):
    k = 2 ** len(modes)
    signals = tuple(map(int, s))
    emissions = [
        list(b.emission(modes, x, signals, 2 * rho).values())
        for x in product((0, 1), repeat=len(modes) + 1)
    ]
    rows = [[v * 8 for v in pi]]
    for one in zip(*emissions):
        y = [a * w for a, w in zip(one, pi)]
        rows.extend([[v - a for v, a in zip(rows[0], y)], y])
    return [(row[:k], row[k:], sum(row[:k]), sum(row[k:])) for row in rows]


def outputs(modes, bank, laws):
    q, z = laws
    # Settings 00 and 10 always yield all zeros and all ones respectively.
    # At 01 the responses are 1 in mode 0, 0 in mode 1.
    j = 2 if len(modes) == 2 else 1 - modes[0]
    y = []
    for a, b1, u, v in bank:
        p = [x * q[3] + w * z[3] for x, w in zip(a, b1)]
        p[0] += u * q[0] + v * z[0]
        p[j] += u * q[1] + v * z[1]
        p[-1] += u * q[2] + v * z[2]
        y.append(p)
    return y


def choose(y):
    values, answers = t.returns(y)
    _, actions = t.choices(values, sum(y[0]))
    i = actions[0]
    return i, answers[i]


def actual(y, plan):
    # H and net are represented in units of 1/2 and 1/32.
    pick, replies = plan
    start = max(2 * pick - 1, 0)
    twice = joint = gross = 0
    for i, a in enumerate(replies):
        row = y[start + i]
        joint += row[a]
        twice += 2 * row[a]
        if len(row) == 4:
            twice += row[a ^ 1] + row[a ^ 2]
        gross += t.payoff(row, a)
    cost = sum(y[0]) if pick else 0
    return twice, joint, cost, gross - cost


def stats(values, mass):
    return {
        k: str(Fraction(v, mass * unit))
        for k, v, unit in zip(("H", "J", "checks", "net"), values, (2, 1, 1, 32))
    }


def condition(modes, rho):
    paths = {h: p for h, p, _ in m.histories(len(modes), 4, 2 * rho)}
    denominator = next(m.histories(len(modes), 4, 2 * rho))[2]
    if sum(map(sum, paths.values())) != denominator:
        raise ArithmeticError("Total history mass")
    conf = {"calibrated": (4, 3), "round": (3, 2), "certain": (1, 1)}
    laws = [{k: input_law(i, *v) for k, v in conf.items()} for i in range(4)]
    rows = {
        k: {
            "before": [0] * 4,
            "after": [0] * 4,
            "better": 0,
            "worse": 0,
            "examples": {},
        }
        for k in conf
    }
    total = 0
    for h in paths:
        alt = swap(h)
        if alt < h:
            continue
        pair = (h, alt)
        banks = [branches(paths[key], modes, h[-1], rho) for key in pair]
        for orient, inputs in enumerate(laws):
            true = [outputs(modes, z, inputs["calibrated"]) for z in banks]
            ceiling = [actual(y, choose(y))[-1] for y in true]
            for key, law in inputs.items():
                plans = (
                    [choose(y) for y in true]
                    if key == "calibrated"
                    else [choose(outputs(modes, z, law)) for z in banks]
                )
                for i, y in enumerate(true):
                    size = sum(y[0])
                    if key == "calibrated":
                        total += size
                    old = actual(y, plans[1 - i])
                    new = actual(y, plans[i])
                    if max(old[-1], new[-1]) > ceiling[i]:
                        raise ArithmeticError("Oracle")
                    row = rows[key]
                    for j in range(4):
                        row["before"][j] += old[j]
                        row["after"][j] += new[j]
                    delta = new[-1] - old[-1]
                    if delta:
                        field = "better" if delta > 0 else "worse"
                        row[field] += size
                        if field not in row["examples"]:
                            row["examples"][field] = {
                                "true": pair[i],
                                "observed": pair[1 - i],
                                "orient": orient,
                                "old": plans[1 - i],
                                "new": plans[i],
                                "change": str(Fraction(delta, 32 * size)),
                            }
    if total != 4 * denominator * 8 * 16 * 16:
        raise ArithmeticError("Display mass")
    for row in rows.values():
        row["delta"] = str(Fraction(row["after"][-1] - row["before"][-1], 32 * total))
        for k in ("before", "after"):
            row[k] = stats(row[k], total)
        for k in ("better", "worse"):
            row[k] = str(Fraction(row[k], total))
    return {
        "request": "joint" if len(modes) == 2 else "single" + str(modes[0]),
        "rho": rho,
        "paths": len(paths),
        "rows": rows,
    }


if __name__ == "__main__":
    print(
        json.dumps(
            [condition(modes, rho) for modes in ((0,), (1,), (0, 1)) for rho in (0, 1)],
            sort_keys=True,
        )
    )
