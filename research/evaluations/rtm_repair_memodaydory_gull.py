"""GULL. Integrate every frozen PLOVER decision against the installation law."""

import json
import sys
from fractions import Fraction as F
from pathlib import Path

import rtm_repair_memodaydory_quail as q


def check(forecasts, policies):
    for mode, rows in forecasts.items():
        for masses, h, path in zip(rows, q.HISTORIES, policies[mode], strict=True):
            stop = max(masses[0])
            gains = [max(masses[j]) + max(masses[j + 1]) - stop for j in (1, 3, 5)]
            if h[-1]:
                gains[0] = 0
            values = [0, *[x - 1 / 64 for x in gains]]
            if max(values) - values[path[0]] > 1e-12:
                raise ArithmeticError("forecast contradicts the frozen decision")
            for j in (1, 3, 5):
                if abs(sum(masses[j]) + sum(masses[j + 1]) - 1) > 1e-12:
                    raise ArithmeticError("invalid mass")


def score(item):
    if set(item["conditions"]) != set(map(str, (F(1, 5), F(2, 5), F(3, 5), F(4, 5)))):
        raise ValueError("unregistered q")
    for prob, policies in item["conditions"].items():
        check(item["forecasts"][prob], policies)
    return q.score(item)


if __name__ == "__main__":
    data = json.loads(Path(sys.argv[1]).read_text())
    print(json.dumps([score(item) for item in data], sort_keys=True))
