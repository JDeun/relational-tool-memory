"""Post hoc bounds over recorded neural routes, using labels only for evaluation."""

import json
import sys
from collections import Counter
from pathlib import Path
from statistics import fmean

from rtm_kv_tools import cases


def bounds(predictions, target):
    union = {tuple(p) for k, p in predictions.items() if k != "direct"}
    if not union:
        raise ValueError("no model routes")
    return {
        "joint": int(tuple(target) in union),
        "mix": int(all(any(p[i] == target[i] for p in union) for i in (0, 1))),
        "same": int(len(union) == 1),
    }


def detail(rows, targets):
    limits = Counter()
    predictions = Counter()
    errors = {k: [] for k in rows[0]["margins"]}
    for r, t in zip(rows, targets, strict=True):
        p = r["predictions"]
        limits.update(bounds(p, t))
        predictions["".join(map(str, p["full"]))] += 1
        if r["edit"]:
            for k, v in errors.items():
                v.extend(
                    abs(a - b)
                    for a, b in zip(r["margins"][k], r["margins"]["full"], strict=True)
                )
    return {
        "n": len(rows),
        "limits": dict(limits),
        "choices": dict(predictions),
        "margins": {
            k: {"mean": fmean(v), "max": max(v), "n": len(v)} for k, v in errors.items()
        },
    }


def grade(raw):
    rows = raw["rows"]
    targets = [c["target"] for i in (0, 1) for c in cases(i)]
    return {
        "all": detail(rows, targets),
        "repeats": [detail(rows[j : j + 16], targets[j : j + 16]) for j in (0, 16)],
    }


if __name__ == "__main__":
    runs = [json.loads(Path(p).read_bytes()) for p in sys.argv[1:]]
    assert [v["tag"] for v in runs] == ["06", "17"]
    print(
        json.dumps(
            {v["tag"]: grade(v) for v in runs},
            allow_nan=False,
            sort_keys=True,
            indent=2,
        )
    )
