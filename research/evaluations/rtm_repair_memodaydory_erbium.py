"""ERBIUM. Evaluate fixed trust, forgetting and attenuation under separate drifts."""

import json
from fractions import Fraction as F
from itertools import product

import rtm_repair_memodaydory_radon as radon

DEFAULT = (F(1, 8), F(1, 4))
TRUST = (F(0), F(0))
IGNORE = (F(1, 2), F(1, 2))
DRIFTS = (
    DEFAULT,
    TRUST,
    IGNORE,
    (F(3, 4), F(1, 8)),
    (F(1, 8), F(3, 4)),
    (F(1), F(1)),
)
ACTIONS = tuple(product(radon.SIGNS, repeat=4))
ANSWERS = tuple((a, b, a * b, w) for a, b, w in radon.TRUTH)
OBJECTIVES = ("hit", "joint")


def drift(weights, rates):
    """Push the old joint mass through independent sign switches exactly once."""
    alpha, beta = rates
    return tuple(
        sum(
            old * (alpha if h != h1 else 1 - alpha) * (beta if d != d1 else 1 - beta)
            for old, (h, d) in zip(weights, radon.STATES, strict=True)
        )
        for h1, d1 in radon.STATES
    )


def score_table(cells):
    """Mass of each correct question and joint correctness for all 16 reports."""
    mass = sum(cells)
    yes = tuple(
        sum(v for v, sign in zip(cells, col, strict=True) if sign == 1)
        for col in zip(*ANSWERS, strict=True)
    )
    joint = dict(zip(ANSWERS, cells, strict=True))
    table = {}
    for action in ACTIONS:
        qhit = tuple(
            good if guess == 1 else mass - good
            for guess, good in zip(action, yes, strict=True)
        )
        table[action] = (qhit, joint.get(action, F(0)))
    return table


def decisions(table):
    # In case of marginal ties, select the most probable complete truth.
    hit = {a: sum(q) for a, (q, _) in table.items()}
    joint = {a: j for a, (_, j) in table.items()}
    return {
        "hit": max(table, key=lambda a: (hit[a], joint[a], a)),
        "joint": max(table, key=lambda a: (joint[a], hit[a], a)),
    }


def conflict(table, best):
    """Even the best secondary outcome at maximal average misses joint optimality."""
    return table[best["hit"]][1] < table[best["joint"]][1]


def empty():
    return {
        "qhit": [F(0)] * 4,
        "joint": F(0),
        "invalid": F(0),
        "corrected": F(0),
        "lost": F(0),
        "joint_corrected": F(0),
        "joint_lost": F(0),
    }


def accumulate(row, table, mass, baseline, action):
    qhit, joint = table[action]
    row["joint"] += joint
    if action[2] != action[0] * action[1]:
        row["invalid"] += mass
    if action != baseline:
        # Two distinct full answers cannot both be correct.
        row["joint_corrected"] += joint
        row["joint_lost"] += table[baseline][1]
    for i, val in enumerate(qhit):
        row["qhit"][i] += val
        if action[i] != baseline[i]:
            row["corrected"] += val / 4
            row["lost"] += (mass - val) / 4


def run():
    methods = {"trust": TRUST, "ignore": IGNORE, "weaken": DEFAULT}
    results = {
        rates: {
            "alpha": rates[0],
            "beta": rates[1],
            "conflict": F(0),
            "scores": {
                goal: {name: empty() for name in (*methods, "oracle")}
                for goal in OBJECTIVES
            },
        }
        for rates in DRIFTS
    }
    totals = dict.fromkeys(DRIFTS, F(0))
    for n, p, c in product(range(5), range(2), range(2)):
        prior = radon.belief(n, 1, p, 1, c)
        weights = {r: drift(prior, r) for r in DRIFTS}
        for case in radon.TARGETS:
            cells = {r: radon.expand(weights[r], *case) for r in DRIFTS}
            tables = {r: score_table(cells[r]) for r in DRIFTS}
            chosen = {r: decisions(tables[r]) for r in DRIFTS}
            for r, result in results.items():
                mass = sum(cells[r])
                totals[r] += mass
                if conflict(tables[r], chosen[r]):
                    result["conflict"] += mass
                for goal, rows in result["scores"].items():
                    baseline = chosen[TRUST][goal]
                    for name, assumed in {**methods, "oracle": r}.items():
                        accumulate(
                            rows[name], tables[r], mass, baseline, chosen[assumed][goal]
                        )
    for r, result in results.items():
        assert totals[r] == 1
        for goal, rows in result["scores"].items():
            for row in rows.values():
                row["hit"] = sum(row["qhit"]) / 4
                assert (
                    row["hit"] - rows["trust"]["hit"] == row["corrected"] - row["lost"]
                )
                assert row["joint"] - rows["trust"]["joint"] == (
                    row["joint_corrected"] - row["joint_lost"]
                )
            assert rows["oracle"][goal] == max(row[goal] for row in rows.values())
    return list(results.values())


if __name__ == "__main__":
    print(json.dumps(run(), default=str, sort_keys=True))
