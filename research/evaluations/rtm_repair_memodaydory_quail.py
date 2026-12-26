"""QUAIL. Exact population scores for already frozen KITE tables.

necessary and zero describe the best available check before an action. called_*
intersects these events with a request. selected_* instead measures the value of
the specific requested port. All six use the true Bayes gain, marginalizing T.
The joint_L* and joint_T* rates condition on one flag at a time. All remaining
scores, including copy_d, are unconditional.
"""

import json
import sys
from collections import Counter
from fractions import Fraction
from itertools import product
from math import prod
from pathlib import Path

import rtm_repair_memodaydory_ibis as ibis

HISTORIES = tuple(product(*[(-1, 1)] * 5, (0, 1)))
REGIMES = ("stop", "D", "V", "K", "force", "adaptive")
COST = Fraction(1, 64)


def branches(action):
    """Indices into the KITE row, including the two leading action columns."""
    return (2,) if action == 0 else (2 * action + 1, 2 * action + 2)


def history_law(hw, q, history):
    """Integer weights by T, KITE answer column, then true XY pair."""
    obs, link = history[:5], history[5]
    rates = [ibis.RATES[j] for j in hw.order]
    split = {t: {b: [0] * 4 for b in range(2, 9)} for t in ibis.S}
    for x, y, r, t in product(ibis.S, repeat=4):
        pair = 2 * (x > 0) + (y > 0)
        ideal = ibis.read(hw, (x, y, r, t), (1,) * 8, 0)
        weight = q.numerator if t < 0 else q.denominator - q.numerator
        weight *= prod(
            rates[i] if sign == ideal[i] else 32 - rates[i]
            for i, sign in enumerate(obs)
        )
        split[t][2][pair] += weight * 32
        for action in (1, 2, 3):
            i = 4 + action
            p = rates[i] if ideal[i] > 0 else 32 - rates[i]
            if action == 1 and link:
                p = 32 if obs[4] > 0 else 0
            minus, plus = branches(action)
            split[t][minus][pair] += weight * (32 - p)
            split[t][plus][pair] += weight * p
    return split


def increments(law):
    """Optimal correct mass gained by a single check, before paying its cost."""
    baseline = max(law[2])
    return [sum(max(law[b]) for b in branches(a)) - baseline for a in range(4)]


def choice(regime, row):
    if regime == "adaptive":
        return row[0]
    if regime == "force":
        return row[1]
    return REGIMES.index(regime)


def add_history(totals, split, link, rows):
    law = {
        b: [a + c for a, c in zip(split[-1][b], split[1][b], strict=True)]
        for b in range(2, 9)
    }
    mass = sum(law[2])
    gains = increments(law)
    assert min(gains) == 0 and (not link or gains[1] == 0)
    necessary = max(gains) > mass * COST
    zero = max(gains) == 0
    for name, row in rows.items():
        if len(row) != 9 or row[0] not in range(4) or row[1] not in range(1, 4):
            raise ValueError("invalid KITE action or row length")
        if any(answer not in range(4) for answer in row[2:]):
            raise ValueError("invalid KITE answer")
        for regime in REGIMES:
            scores = totals[regime][name]
            action = choice(regime, row)
            called = action != 0
            scores["mass"] += mass
            scores["calls"] += mass * called
            scores["copy_d"] += mass * (link == 1 and action == 1)
            scores["necessary"] += mass * necessary
            scores["zero"] += mass * zero
            scores["called_necessary"] += mass * (called and necessary)
            scores["called_zero"] += mass * (called and zero)
            scores["selected_necessary"] += mass * (
                called and gains[action] > mass * COST
            )
            scores["selected_zero"] += mass * (called and gains[action] == 0)
            scores[f"mass_L{link}"] += mass
            for t in ibis.S:
                scores[f"mass_T{t}"] += sum(split[t][2])
            for b in branches(action):
                answer = row[b]
                right = law[b][answer]
                scores["joint"] += right
                scores[f"joint_L{link}"] += right
                for t in ibis.S:
                    scores[f"joint_T{t}"] += split[t][b][answer]
                scores["fixed"] += right * (row[2] != answer)
                scores["lost"] += law[b][row[2]] * (row[2] != answer)


def normalize(counts):
    mass = counts["mass"]
    result = {}
    for key, value in counts.items():
        if key.startswith("mass"):
            continue
        divisor = (
            counts[key.replace("joint", "mass")] if key.startswith("joint_") else mass
        )
        result[key] = Fraction(value, divisor)
    # Two different consistent triples (X,Y,XY) agree on exactly one sign.
    result["hit"] = (1 + 2 * result["joint"]) / 3
    result["net"] = result["joint"] - COST * result["calls"]
    return {key: str(value) for key, value in result.items()}


def condition(hw, q, policies):
    totals = {regime: {name: Counter() for name in policies} for regime in REGIMES}
    if not policies or any(len(table) != len(HISTORIES) for table in policies.values()):
        raise ValueError("expected one row for each of the 64 histories")
    for i, history in enumerate(HISTORIES):
        split = history_law(hw, q, history)
        rows = {name: table[i] for name, table in policies.items()}
        add_history(totals, split, history[-1], rows)
    # Eight equally likely (X,Y,R), two links, switch, five signs and one reply.
    denominator = 16 * q.denominator * 32**6
    for group in totals.values():
        for name, counts in group.items():
            assert counts["mass"] == denominator
            assert counts["mass_L1"] * 2 == denominator
            assert counts["mass_T-1"] == denominator * q
            assert counts["joint"] == (
                totals["stop"][name]["joint"] + counts["fixed"] - counts["lost"]
            )
    return {
        regime: {name: normalize(counts) for name, counts in group.items()}
        for regime, group in totals.items()
    }


def score(item):
    hw = ibis.wiring(item["device"])
    return {
        "device": item["device"],
        "conditions": {
            q: condition(hw, Fraction(q), policies)
            for q, policies in item["conditions"].items()
        },
    }


if __name__ == "__main__":
    frozen = json.loads(Path(sys.argv[1]).read_text(encoding="utf-8"))
    print(json.dumps([score(item) for item in frozen], sort_keys=True))
