"""TOPMAST. Integer audit of applying a switch probability to paired scores.

Positive event counts act as population masses. With exactly eight switches
and 24 holds, weighting switches by three makes total stratum weights equal.
"""

import json
from collections import Counter, defaultdict
from itertools import combinations, product

OUT = tuple(product((1, -1), repeat=2))
NAMES = ("marginal", "weighted", "gated", "map")
METRICS = ("individual", "joint", "flip", "hold", "balanced")
DENOM = (64, 32, 8, 24, 48)


def contexts(n):
    for i, j, k in combinations(range(1, n), 3):
        yield i, j - i, k - j, n - k


def masses():
    groups = defaultdict(list)
    for row in contexts(19):
        groups[row[1] + row[2]].append(row)
    for row in contexts(13):
        for other in groups[8 - row[1] - row[2]]:
            yield row, other


def decide(row):
    a, b, c, d = row
    h, f = a + d, 3 * (b + c)
    u, v = a - d, b - c

    def signs(x, y):
        return (1 if x + y > 0 else -1, 1 if x - y > 0 else -1)

    result = {
        "marginal": signs(u, v),
        "weighted": signs(u, 3 * v),
        "gated": signs(h * u, 3 * f * v),
        "map": max(zip(OUT, (a, 3 * b, 3 * c, d), strict=True), key=lambda z: z[1])[0],
    }
    # The sign comparator is independent of the common positive denominator.
    clean = abs(u) != abs(v) and abs(u) != abs(3 * v) and abs(h * u) != abs(3 * f * v)
    return result, clean


def tally(rows, rule):
    correct = flip = hold = 0
    for row, action in zip(rows, rule, strict=True):
        for count, truth in zip(row, OUT, strict=True):
            correct += count * ((truth[0] == action[0]) + (truth[1] == action[1]))
            if truth == action:
                if truth[0] == truth[1]:
                    hold += count
                else:
                    flip += count
    return correct, flip + hold, flip, hold, 3 * flip + hold


def analyze(rows):
    choices, clean = zip(*(decide(row) for row in rows), strict=True)
    rules = {key: tuple(c[key] for c in choices) for key in NAMES}
    by_rule = {rule: tally(rows, rule) for rule in product(OUT, repeat=2)}
    scores = {key: by_rule[rule] for key, rule in rules.items()}
    top = tuple(map(max, zip(*by_rule.values(), strict=True)))
    if scores["marginal"][0] != top[0] or scores["map"][4] != top[4]:
        raise ArithmeticError("Optimality mismatch")
    return scores, top, all(clean), rules["weighted"] != rules["gated"]


def collect(out, scores, top, changed):
    out["distributions"] += 1
    out["changed"] += int(changed)
    for i, metric in enumerate(METRICS):
        for name in NAMES:
            out[metric + "Best_" + name] += scores[name][i] == top[i]
        diff = scores["gated"][i] - scores["weighted"][i]
        out[metric + "Gain"] += diff > 0
        out[metric + "Loss"] += diff < 0
        out[metric + "Tie"] += diff == 0
        out[metric + "Net"] += diff
    for a, b in ((0, 4), (0, 1), (2, 3)):
        u, v = [scores["gated"][j] - scores["weighted"][j] for j in (a, b)]
        prefix = METRICS[a] + "_" + METRICS[b]
        out[prefix + "BothGain"] += u > 0 and v > 0
        out[prefix + "BothLoss"] += u < 0 and v < 0
        out[prefix + "GainLoss"] += u > 0 and v < 0
        out[prefix + "LossGain"] += u < 0 and v > 0


def report():
    result = {"all": Counter(), "withoutSignTies": Counter()}
    for rows in masses():
        scores, top, clean, changed = analyze(rows)
        collect(result["all"], scores, top, changed)
        if clean:
            collect(result["withoutSignTies"], scores, top, changed)
    # i flips in context one and 8-i in context two, each split into
    # two nonempty orientations. Do the same for 13-i and 11+i holds.
    expected = sum((i - 1) * (12 - i) * (7 - i) * (10 + i) for i in range(2, 7))
    if result["all"]["distributions"] != expected:
        raise ArithmeticError("Incomplete grid")
    return {
        "populations": result,
        "denominators": dict(zip(METRICS, DENOM, strict=True)),
        "checks": 16 * expected,
    }


if __name__ == "__main__":
    print(json.dumps(report(), sort_keys=True, indent=2))
