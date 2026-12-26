"""FALCON joins frozen SWIFT paths to LOON truth. Counts use whole events.

hit, fixed, lost are ordered X, Y, XY. Positive changes favor the named path
over mid. loo is the minimum joint count difference after deleting one event.
loo_mid reverses the comparison before taking the minimum. Net scores and
leave-one-out net differences are means after charging 1/64 per check.
"""

import json
import sys
from fractions import Fraction
from itertools import product
from pathlib import Path

ANSWERS = tuple((x, y, x * y) for x, y in product((-1, 1), repeat=2))
FIXED = {"stop": 0, "D": 1, "V": 2, "K": 3}


def decode(regime, frozen, events):
    if len(frozen) != 3 * len(events):
        raise ValueError("Frozen path length differs from event count")
    path = []
    for event, code, sign, answer in zip(
        events, frozen[::3], frozen[1::3], frozen[2::3], strict=True
    ):
        action = int(code)
        if code not in "0123" or answer not in "0123":
            raise ValueError("Invalid action or answer")
        if action != FIXED.get(regime, action) or (regime == "force" and not action):
            raise ValueError("Action contradicts regime")
        expected = "0" if not action else {-1: "-", 1: "+"}[event[5 + action]]
        if sign != expected:
            raise ValueError("Observation does not match selected port")
        path.append((action, ANSWERS[int(answer)]))
    return path


def score(path, mid, events, truth):
    n = len(events)
    if n < 2:
        raise ValueError("Leave-one-out comparisons need at least two events")
    joint = copy_d = 0
    actions = [0] * 4
    hit, fixed, lost = [0] * 3, [0] * 3, [0] * 3
    splits = {
        key: {str(v): {"n": 0, "joint": 0} for v in values}
        for key, values in (("L", (0, 1)), ("T", (-1, 1)))
    }
    joint_diff, net_diff = [], []
    for (action, answer), (base_action, base), event, (x, y, _, t) in zip(
        path, mid, events, truth, strict=True
    ):
        actual = (x, y, x * y)
        win = answer == actual
        joint += win
        actions[action] += 1
        link = event[5]
        copy_d += action == 1 and link == 1
        for j in range(3):
            good = answer[j] == actual[j]
            before = base[j] == actual[j]
            hit[j] += good
            fixed[j] += good and not before
            lost[j] += before and not good
        for key, value in (("L", link), ("T", t)):
            group = splits[key][str(value)]
            group["n"] += 1
            group["joint"] += win
        diff = win - (base == actual)
        joint_diff.append(diff)
        net_diff.append(64 * diff - bool(action) + bool(base_action))
    calls = n - actions[0]
    assert sum(hit) == n + 2 * joint
    return {
        "n": n,
        "joint": joint,
        "hit": hit,
        "calls": calls,
        "net": str(Fraction(64 * joint - calls, 64 * n)),
        "D": actions[1],
        "V": actions[2],
        "K": actions[3],
        "copy_d": copy_d,
        "fixed": fixed,
        "lost": lost,
        "loo": sum(joint_diff) - max(joint_diff),
        "loo_mid": min(joint_diff) - sum(joint_diff),
        "loo_net": str(Fraction(sum(net_diff) - max(net_diff), 64 * (n - 1))),
        "loo_net_mid": str(Fraction(min(net_diff) - sum(net_diff), 64 * (n - 1))),
        **splits,
    }


def evaluate(sample, frozen):
    events, truth = sample["events"], sample["truth"]
    if frozen.keys() != {*FIXED, "adaptive", "force"}:
        raise ValueError("Expected all six regimes")
    result = {}
    for regime, records in frozen.items():
        paths = {
            name: decode(regime, record, events) for name, record in records.items()
        }
        result[regime] = {
            name: score(path, paths["mid"], events, truth)
            for name, path in paths.items()
        }
    return result


def run(loon, swift):
    result = []
    for sample, frozen in zip(loon, swift, strict=True):
        if (
            any(sample[k] != frozen[k] for k in ("device", "seed"))
            or sample["conditions"].keys() != frozen["conditions"].keys()
        ):
            raise ValueError("Unmatched LOON and SWIFT conditions")
        conditions = {
            q: evaluate(data, frozen["conditions"][q])
            for q, data in sample["conditions"].items()
        }
        result.append({"device": sample["device"], "conditions": conditions})
    return result


if __name__ == "__main__":
    loon, swift = (
        json.loads(Path(path).read_text(encoding="utf-8")) for path in sys.argv[1:]
    )
    print(json.dumps(run(loon, swift), sort_keys=True, separators=(",", ":")))
