"""Score all observable responses by rational mass, then compare with moments."""

import json
import sys
from collections import Counter
from fractions import Fraction as F
from math import comb
from pathlib import Path

import rtm_repair_memodaydory_sentinel_calls as task
from rtm_repair_memodaydory_sentinel_law import exact


def events(rows, truth):
    if len(rows) != 9216 or len(truth) != len(rows):
        raise ValueError("Incomplete panels")
    counts = Counter()
    for i, (line, y) in enumerate(zip(rows, truth, strict=True)):
        if (
            not isinstance(line, str)
            or len(line) != 12
            or set(line) - {"0", "1"}
            or y not in ("0", "1")
        ):
            raise ValueError("Unexpected fields")
        a, b = divmod(i // 1024, 3)
        h = [int(line[j] != line[j + 1]) for j in (0, 2, 4)]
        agreement = int((line[6] == y) == (line[7] != line[8]))
        if line[9:] != "".join(
            map(
                str,
                (
                    int(h[0] != h[1]),
                    int(h[0] != h[2]),
                    int(y) if agreement else 1 - int(y),
                ),
            )
        ):
            raise ValueError("Intervention or forecast mismatch")
        counts[a, b, int(line[9]), int(line[10]), agreement] += 1
    return counts


def mass(counts, panel, r, wrong=False):
    classes = [F(n, 4) for n in task.PANELS[panel]]
    result = Counter()
    for (a, b, same, other, hit), freq in counts.items():
        p = classes[a] * (r * int(a == b) + (1 - r) * classes[b])
        result[other if wrong else same, hit] += p * F(freq, 1024)
    if sum(result.values()) != 1:
        raise ArithmeticError("Missing probability mass")
    return result


def risk(rate, m):
    u, no, yes = map(F, rate)
    brier = forced = abstain = F(0)
    for (flag, hit), weight in m.items():
        q = yes if flag else no
        brier += weight * (q - hit) ** 2
        abstain += weight * (q == F(1, 2))
        forced += weight * (F(1, 2) if q == F(1, 2) else int((q > F(1, 2)) == hit))
    return {"brier": brier, "forced": forced, "abstain": abstain, "meanTrust": u}


def evaluate(counts, panel, r, policies):
    m = mass(counts, panel, r)
    alternate = mass(counts, panel, r, True)
    ref = exact(panel, r)
    p = m[1, 0] + m[1, 1]
    b = m[1, 1] + m[0, 1]
    train = m[0, 0] + m[1, 1]
    if (p, b, m[1, 1] / p, m[0, 1] / (1 - p), train) != tuple(
        ref[k] for k in ("pass", "base", "hitPass", "hitFail", "train")
    ):
        raise ArithmeticError("Analytic distribution mismatch")
    if (
        alternate[1, 1] != b / 2
        or alternate[0, 1] != b / 2
        or alternate[0, 0] != (1 - b) / 2
    ):
        raise ArithmeticError("Other condition is informative")
    calibration = [comb(32, k) * train**k * (1 - train) ** (32 - k) for k in range(33)]
    if sum(calibration) != 1 or len(policies) != 33:
        raise ArithmeticError("Bad history weights")
    results = {}
    for name in task.POLICIES:
        totals = Counter()
        for weight, entry in zip(calibration, policies, strict=True):
            scores = risk(
                entry[name], alternate if name in ("irrelevant", "wrongUpdate") else m
            )
            for key, value in scores.items():
                totals[key] += weight * value
        if name in ref["policies"] and dict(totals) != ref["policies"][name]:
            raise ArithmeticError("Risk mismatch " + name)
        results[name] = dict(totals)
    if results["irrelevant"] != results["base"]:
        raise ArithmeticError("No-information baseline changed")
    return {
        "pass": p,
        "hitPass": m[1, 1] / p,
        "hitFail": m[0, 1] / (1 - p),
        "train": train,
        "policies": results,
    }


def grade(folder):
    raw = folder / "predictions.json"
    target = folder / "targets.json"
    if (folder / "outputs.sha256").read_text() != "".join(
        task.sha(p) + "  " + p.name + "\n" for p in (raw, target)
    ):
        raise ValueError("Invalid seals")
    doc = json.loads(raw.read_text())
    answers = json.loads(target.read_text())
    if doc != task.predict() or answers != {
        "registration": task.REG,
        "predictions": task.sha(raw),
        "target": "".join(str(t(2, 1)) for _, _, _, t in task.worlds()),
    }:
        raise ValueError("Device replay mismatch")
    counts = events(doc["observations"], answers["target"])
    rows = {
        name: {
            str(r): evaluate(counts, name, r, doc["policies"][name][str(r)])
            for r in task.LEVELS
        }
        for name in task.PANELS
    }

    def safety(name):
        return all(
            (
                m["policies"][name]["brier"] < m["policies"]["base"]["brier"]
                if F(r)
                else m["policies"][name]["brier"] <= m["policies"]["base"]["brier"]
            )
            for row in rows.values()
            for r, m in row.items()
        )

    return {
        "registration": task.REG,
        "verified": True,
        "safe": {k: safety(k) for k in task.POLICIES},
        "adoption": False,
        "cases": len(answers["target"]),
        "results": rows,
    }


if __name__ == "__main__":
    print(
        json.dumps(
            grade(Path(sys.argv[1])), sort_keys=True, default=str, allow_nan=False
        )
    )
