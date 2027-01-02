"""ASTERN. Bayes diagnosis of a sensor change versus a recording fault."""

import json
from collections import Counter
from fractions import Fraction
from itertools import product

TIMES = (1, 2, 3)
TARGETS = ("F", "G3")
HISTORY_SCALE = 2 * 2 * 3 * 4**8  # B, R, onset and eight ordinary errors
TOTAL = HISTORY_SCALE * 4 * 8  # prior in quarters and one audit in eighths


def likelihood(c, s, base, response, onset, cause):
    """Integer likelihood in units of 1/4**8 conditional on B, R, T, F."""
    result = 1
    for t, (ct, st) in enumerate(zip(c, s, strict=True)):
        active = int(t >= onset)
        direction = base ^ (cause & active)
        record = direction ^ ((1 - cause) & active)
        result *= (3 if ct == record else 1) * (3 if st == response ^ record else 1)
    return result


def ordinary(c, s):
    """Marginalize R and verify equality of the record laws before using p."""
    weights = Counter()
    for b, r, onset in product((0, 1), (0, 1), TIMES):
        wt = likelihood(c, s, b, r, onset, 0)
        if wt != likelihood(c, s, b, r, onset, 1):
            raise ArithmeticError("Record exposes the cause")
        weights[b, onset] += wt
    return weights


def branches(weights, quarters):
    """Return target masses by action and observed audit bit. Stop has one row."""
    rows = {key: [[[0, 0]]] + [[[0, 0], [0, 0]] for _ in TIMES] for key in TARGETS}
    for (b, onset), weight in weights.items():
        for f, prior in enumerate((4 - quarters, quarters)):
            mass = weight * prior
            for key, bit in (("F", f), ("G3", b ^ f)):
                rows[key][0][0][bit] += 8 * mass
                for k in TIMES:
                    direction = b ^ (f & int(k >= onset))
                    rows[key][k][direction][bit] += 7 * mass
                    rows[key][k][1 - direction][bit] += mass
    return rows


def policy(actions, mass, optional):
    """The audit charge is 1/32. Forced policies compare the same charge."""
    gross = [sum(map(max, action)) for action in actions]
    net = [32 * value - (mass if i else 0) for i, value in enumerate(gross)]
    peak = max(net if optional else net[1:])
    winners = tuple(
        i for i, value in enumerate(net) if value == peak and (optional or i)
    )
    return winners, gross[winners[0]], peak


def share(value, total=TOTAL):
    return str(Fraction(value, total))


def distribution(counts):
    if sum(counts.values()) != TOTAL:
        raise ArithmeticError("Invalid policy mass")
    return {str(k): share(v) for k, v in sorted(counts.items())}


def joint_summary(policies, records):
    no_overlap = chosen_differ = 0
    witness = None
    for (c, s, mass, actions), (left, right) in zip(records, policies, strict=True):
        if left[0] != right[0]:
            chosen_differ += mass
        if set(left).isdisjoint(right):
            no_overlap += mass
            if witness is None:
                witness = {
                    "C": "".join(map(str, c)),
                    "S": "".join(map(str, s)),
                    "mass": share(mass),
                    "F": left,
                    "G3": right,
                    "hitsByAction": {
                        key: [share(sum(map(max, a)), mass) for a in actions[key]]
                        for key in TARGETS
                    },
                }
    return {
        "disjoint": share(no_overlap),
        "differentChoice": share(chosen_differ),
        "firstDisjoint": witness,
    }


def summarize(records, target):
    correct = [0] * 4
    answer_ties = [0] * 4
    for _, _, mass, both in records:
        for k, action in enumerate(both[target]):
            if sum(map(sum, action)) != mass:
                raise ArithmeticError("Invalid branch mass")
            correct[k] += sum(map(max, action))
            answer_ties[k] += sum(x + y for x, y in action if x == y)
    scores = {
        "hits": [share(x) for x in correct],
        "answerTies": [share(x) for x in answer_ties],
        "uniformHit": share(sum(correct[1:]), 3 * TOTAL),
        "uniformNet": share(32 * sum(correct[1:]) - 3 * TOTAL, 96 * TOTAL),
    }
    choices = {}
    for kind in ("forced", "optional"):
        optimum, selected = Counter(), Counter()
        hit = net = strict = 0
        choices[kind] = []
        for _, _, mass, both in records:
            winners, value, utility = policy(both[target], mass, kind == "optional")
            optimum["".join(map(str, winners))] += mass
            selected[winners[0]] += mass
            if len(winners) == 1:
                strict += mass
            hit += value
            net += utility
            choices[kind].append(winners)
        scores[kind] = {
            "hit": share(hit),
            "gainOverStop": share(hit - correct[0]),
            "net": share(net, 32 * TOTAL),
            "strict": share(strict),
            "tie": share(TOTAL - strict),
            "optima": distribution(optimum),
            "selected": distribution(selected),
        }
    return scores, choices


def evaluate(histories, quarters):
    records = []
    for c, s, weights in histories:
        mass = 32 * sum(weights.values())
        both = branches(weights, quarters)
        if both["F"][0][0] != [mass * (4 - quarters) // 4, mass * quarters // 4]:
            raise ArithmeticError("Ordinary records changed prior")
        if any(
            sum(x[k] for x in a) != both[key][0][0][k]
            for key in TARGETS
            for a in both[key][1:]
            for k in (0, 1)
        ):
            raise ArithmeticError("Audit failed to marginalize")
        records.append((c, s, mass, both))
    f, first = summarize(records, "F")
    g, second = summarize(records, "G3")
    if g["hits"][3] != "7/8" or g["forced"]["hit"] != "7/8":
        raise ArithmeticError("Final-direction bound")
    return {
        "p": share(quarters, 4),
        "F": f,
        "G3": g,
        "comparison": {
            kind: joint_summary(zip(first[kind], second[kind], strict=True), records)
            for kind in first
        },
    }


def run():
    histories = [
        (bits[:4], bits[4:], ordinary(bits[:4], bits[4:]))
        for bits in product((0, 1), repeat=8)
    ]
    if sum(sum(w.values()) for _, _, w in histories) != HISTORY_SCALE:
        raise ArithmeticError("Incomplete ordinary law")
    return {
        "experiment": "ASTERN",
        "records": len(histories),
        "identicalConditionalLaws": True,
        "order": ["stop", "D1", "D2", "D3"],
        "cost": "1/32",
        "results": [evaluate(histories, p) for p in (1, 2, 3)],
    }


if __name__ == "__main__":
    print(json.dumps(run(), sort_keys=True, separators=(",", ":")))
