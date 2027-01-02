"""R9074 post-hoc sensitivity. Count all equally likely random audit sets exactly."""

import json
from collections import Counter
from fractions import Fraction
from math import comb

import numpy as np
import rtm_repair_memodayanchorvote_data as anchor
import rtm_repair_memodayproofbudget_data as data


def distribution(values, k):
    n = len(values)
    if not 0 <= k <= n:
        raise ValueError("Not a feasible group count")
    counts = [Counter() for _ in range(k + 1)]
    counts[0][0] = 1
    for i, value in enumerate(values):
        for j in range(min(k, i + 1), 0, -1):
            for total, freq in counts[j - 1].items():
                counts[j][total + int(value)] += freq
    row = counts[k]
    expected = sum(key * cnt for key, cnt in row.items())
    if sum(row.values()) != comb(n, k) or expected * n != comb(n, k) * sum(values) * k:
        raise ValueError("Mass or first moment mismatch")
    return row


def summary(values, observed):
    row = distribution(values, min(16, len(values)))
    total = sum(row.values())

    def quantile(a):
        running = 0
        for value, count in sorted(row.items()):
            running += count
            if 40 * running >= a * total:
                return value
        raise AssertionError("Empty distribution")

    tail = sum(count for value, count in row.items() if value >= observed)
    return {
        "groups": len(values),
        "subsets": total,
        "atLeast": tail,
        "fractionAtLeast": float(Fraction(tail, total)),
        "mean": sum(key * cnt for key, cnt in row.items()) / total,
        "interval": [quantile(1), quantile(39)],
        "learned": int(observed),
    }


def report():
    pol = data.read(9072)
    grade = data.read(9073)
    truth = anchor.labels()
    result = {}
    for phase, key in enumerate(("clean", "swapped", "missing")):
        counts = []
        gains = []
        correct = pol["pred"][phase, 4] == truth
        change = correct[0].astype(int) - correct[1].astype(int)
        for i, row in enumerate(pol["ids"][phase]):
            for c in np.unique(row[row >= 0]):
                selected = (row == c) & (c != i)
                counts.append(int(selected.sum()))
                gains.append(int(change[i, selected].sum()))
        obs = grade["prevented"][phase, 0]
        benefit = grade["hits"][phase, 0, 1] - grade["hits"][phase, 4, 1]
        np.testing.assert_equal(change[pol["blocked"][phase, 0]].sum(), benefit)
        result[key] = {
            "prevented": summary(counts, obs),
            "internalGain": summary(gains, benefit),
        }
    return result


if __name__ == "__main__":
    print(json.dumps(report(), indent=2))
