"""Grade two unseen panels with one block per previously observed world."""

import json
import sys
from pathlib import Path

from rtm_dialog_recount import verify

METRICS = ("first", "second", "both")
PRIMARY = ("q06", "q17")
BASE = ("uniform", "stay", "linear", "quad", "pattern")
DIRECT = (*BASE, "linear_ec", *(k + "_fixed" for k in BASE))
METHODS = (
    "oracle",
    "fixed",
    *DIRECT,
    *PRIMARY,
    "reverse06",
    "reverse17",
    *(k + suffix for k in PRIMARY for suffix in ("_ec", "_fixed")),
)


def _hits(left, right):
    return left[0] == right[0], left[1] == right[1], left == right


def _contrast(a, b):
    diff = [i - j for i, j in zip(a, b, strict=True)]
    return {"gap": sum(diff), "leave_min": sum(diff) - max(diff)}


def grade(panel, trial):
    audit = verify(panel, trial)
    rows = trial["rows"]
    if set(rows) != set(METHODS):
        raise ValueError("unexpected method set")
    labels, weights = panel["labels"], panel["weights"]
    n = len(labels)
    mass = sum(map(sum, weights))
    stay_mass = sum(weights[i][i] for i in range(n))
    methods, blocks = {}, {}
    for key, records in rows.items():
        blocks[key] = {m: [0] * n for m in METRICS}
        plain = dict.fromkeys(METRICS, 0)
        changes = {m: {"gain": 0, "loss": 0} for m in METRICS}
        split = {"stay": 0, "change": 0}
        for idx, (_, second, _, prediction) in enumerate(records):
            old, now = divmod(idx, n)
            if key.endswith("_fixed") and second != records[old * n][1]:
                raise ValueError("second action depends on the reply in a fixed policy")
            w = weights[old][now]
            actual = labels[now]
            hits = _hits(labels[prediction], actual)
            baseline = _hits(labels[rows["uniform"][idx][3]], actual)
            for metric, hit, ref in zip(METRICS, hits, baseline, strict=True):
                blocks[key][metric][old] += w * hit
                plain[metric] += hit
                if hit != ref:
                    changes[metric]["gain" if hit else "loss"] += w
            split["stay" if old == now else "change"] += w * hits[2]
        weighted = trial["metrics"][key]
        if any(sum(blocks[key][m]) != weighted[m] for m in METRICS):
            raise ArithmeticError("old-world block sum mismatch")
        methods[key] = {
            "weighted": weighted,
            "unweighted": plain,
            "vs_uniform": changes,
            **split,
        }
    comparisons = {
        candidate: {
            ref: {m: _contrast(blocks[candidate][m], blocks[ref][m]) for m in METRICS}
            for ref in (*DIRECT, candidate + "_fixed")
        }
        for candidate in PRIMARY
    }
    passed = {
        k: all(
            min(d["gap"], d["leave_min"]) > 0
            for controls in table.values()
            for d in controls.values()
        )
        for k, table in comparisons.items()
    }
    return {
        "mass": mass,
        "split_mass": {"stay": stay_mass, "change": mass - stay_mass},
        "verify": audit,
        "methods": methods,
        "comparisons": comparisons,
        "pass": passed,
        "repairs": trial["repairs"],
        "checks": trial["checks"],
    }


def summary(protocol, trials):
    result = {}
    for tag, trial in zip(("A", "B"), trials, strict=True):
        if trial["tag"] != tag or len(protocol[tag]["labels"]) != 32:
            raise ValueError("wrong cohort or world count")
        result[tag] = grade(protocol[tag], trial)
    return result


if __name__ == "__main__":
    if len(sys.argv) != 4:
        raise SystemExit("expected protocol.json a.json b.json")
    protocol, a, b = [json.loads(Path(p).read_bytes()) for p in sys.argv[1:]]
    print(
        json.dumps(
            summary(protocol, [a, b]),
            sort_keys=True,
            separators=(",", ":"),
            allow_nan=False,
        )
    )
