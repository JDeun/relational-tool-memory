"""Public regrading and exhaustive checks of indistinguishable observations."""

import json
import sys
from collections import Counter
from pathlib import Path

import rtm_repair_memodaydory_mirror_calls as calls
from rtm_repair_memodaydory_mirror_audit import audit


def metrics(rows, truth, index):
    a = [row[index] for row in rows]
    hit = sum(y == s for s, y in zip(a, truth, strict=True))
    uncertain = a.count("?")
    return {
        "answeredHits": hit,
        "abstentions": uncertain,
        "brier": (len(a) - hit - 0.75 * uncertain) / len(a),
    }


def count(block, truth, independent):
    stats = audit(block, truth, independent)
    phases = ("initial", "observed", "wrong", "withdrawn", "restored")
    arms = {}
    for arm, rows in block["bits"].items():
        result = {name: metrics(rows, truth, i) for i, name in enumerate(phases)}
        if (
            result["observed"] != stats["after"][arm]
            or result["restored"] != result["observed"]
        ):
            raise ArithmeticError("Revision or tally error")
        arms[arm] = result
    return {**stats, "stages": arms, "selectedSame": block["plans"].count("0")}


def grade(folder):
    raw = folder / "predictions.json"
    target = folder / "targets.json"
    sealed = "".join(calls.sha(p) + "  " + p.name + "\n" for p in (raw, target))
    if (folder / "outputs.sha256").read_text() != sealed:
        raise ValueError("Invalid artifact digest")
    data = json.loads(raw.read_text())
    outcomes = json.loads(target.read_text())
    if (
        data.pop("registration") != calls.REG
        or outcomes.pop("registration") != calls.REG
        or outcomes.pop("predictions") != calls.sha(raw)
    ):
        raise ValueError("Wrong registration")
    if set(data) != set(calls.NAMES) or set(outcomes) != set(data):
        raise ValueError("Unknown dataset")
    result = {}
    for i, k in enumerate(calls.NAMES):
        result[k] = count(data[k], outcomes[k], i == 1)
    hist = {}
    for key, block in data.items():
        hist[key] = Counter((i % 4, row) for i, row in enumerate(block["calls"]))
    same = hist["independent"] == Counter(
        {k: 4 * n for k, n in hist["structured"].items()}
    )
    if not same:
        raise ArithmeticError("Matched histories differ")
    return {
        "registration": calls.REG,
        "conditional": result,
        "jointViews": len(hist["structured"]),
        "identicalVisibleDistributions": same,
        "verified": True,
        "adoption": False,
    }


if __name__ == "__main__":
    print(json.dumps(grade(Path(sys.argv[1])), sort_keys=True, allow_nan=False))
