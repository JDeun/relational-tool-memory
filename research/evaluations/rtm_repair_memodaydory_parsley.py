"""PARSLEY. Pair predictions on each original held-out event and score once."""

import json
import sys
from pathlib import Path


def counts(predictions, truth):
    """mid_fixed and mid_lost count gains and losses of mid over each comparator."""
    baseline = [v == y for (_, v), y in zip(predictions["mid"], truth, strict=True)]
    result = {}
    for name, entries in predictions.items():
        correct = called = fixed = lost = 0
        for (action, answer), y, mid in zip(entries, truth, baseline, strict=True):
            if action not in range(7) or answer not in range(4) or y not in range(4):
                raise ValueError("invalid action or answer")
            hit = answer == y
            correct += hit
            called += action != 0
            fixed += mid and not hit
            lost += hit and not mid
        result[name] = {
            "correct": correct,
            "called": called,
            "mid_fixed": fixed,
            "mid_lost": lost,
        }
    return result


def rates(data, n):
    return {
        name: {
            **row,
            "joint": row["correct"] / n,
            "calls": row["called"] / n,
            "net": (64 * row["correct"] - row["called"]) / (64 * n),
        }
        for name, row in data.items()
    }


def grade(records, blocks):
    labels = {(b["device"], b["q"]): b["answers"] for b in blocks}
    if not labels or len(labels) != len(blocks):
        raise ValueError("empty or duplicate test conditions")
    size = len(next(iter(labels.values())))
    if not size or any(len(v) != size for v in labels.values()):
        raise ValueError("each condition must have the same positive event count")
    totals, conditions = {}, []
    for record in records:
        device, q = record["device"], record["q"]
        truth = labels.pop((device, q))
        data = counts(record["predictions"], truth)
        if not totals:
            totals = {name: dict.fromkeys(row, 0) for name, row in data.items()}
        if data.keys() != totals.keys():
            raise ValueError("different policy sets across conditions")
        for name, row in data.items():
            for key, value in row.items():
                totals[name][key] += value
        conditions.append(
            {"device": device, "q": q, "n": size, "policies": rates(data, size)}
        )
    if labels:
        raise ValueError("missing predictions")
    # Equal event counts make pooling equivalent to the equal-condition mean.
    n = size * len(conditions)
    return {"n": n, "aggregate": rates(totals, n), "conditions": conditions}


if __name__ == "__main__":
    predictions = json.loads(Path(sys.argv[1]).read_text(encoding="utf-8"))
    events = json.loads(Path(sys.argv[2]).read_text(encoding="utf-8"))
    print(json.dumps(grade(predictions, events), sort_keys=True))
