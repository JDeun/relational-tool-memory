"""Post hoc policy-switching upper bounds and project-weight sensitivity."""

import json
import sys
from pathlib import Path

import numpy as np
from rtm_lib_grade import _ranks

SELECTED = ("inside", "current", "linear")
PAIRS = ("removed", "current", "linear", "late")


def union(ranks, controls, threshold):
    # Each row refers to one project. Oracle may switch method at each event.
    direct_hits = unique = inside = eligible = pair_gain = pair_base = 0
    for project in ranks:
        first = []
        for event in project:
            old = any(event[k] <= threshold for k in controls)
            hit = event["inside"] <= threshold
            direct_hits += int(old)
            inside += int(hit)
            unique += int(hit and not old)
            if np.isfinite(event["inside"]):
                first.append((old, old or hit))
        if len(first) >= 2:
            eligible += 1
            a, b = first[:2]
            win = a[0] and b[0]
            pair_base += int(win)
            pair_gain += int(a[1] and b[1] and not win)
    return {
        "any_control": direct_hits,
        "inside": inside,
        "unique": unique,
        "pairs": eligible,
        "pair_base": pair_base,
        "pair_gain": pair_gain,
    }


def alerts(raw, ranks):
    totals = {}
    for name in SELECTED:
        n = real = one = ten = 0
        for project, rows in zip(raw["projects"], ranks, strict=True):
            bits = project["alarm"][name]
            n += bits.count("1")
            for event, row in zip(project["events"], rows, strict=True):
                if bits[event["t"]] == "1":
                    real += 1
                    one += int(row[name] <= 1)
                    ten += int(row[name] <= 10)
        totals[name] = {"alerts": n, "actual": real, "one": one, "ten": ten}
    return totals


def sensitivity(ranks, seed):
    rng = np.random.default_rng(seed)
    rows = [x for x in ranks if x]
    idx = rng.integers(len(rows), size=(10000, len(rows)))
    result = {}
    for k in PAIRS:
        differences = np.array(
            [np.mean([1 / e["inside"] - 1 / e[k] for e in project]) for project in rows]
        )
        spread = differences[idx].mean(1)
        result[k] = {
            "mean": float(differences.mean()),
            "interval": np.quantile(spread, [0.025, 0.975]).tolist(),
        }
    return result


def summary(raw, target, j):
    assert raw["cohort"] == target["cohort"] == "AB"[j]
    ranks = [
        [_ranks(e, set(raw["methods"])) for e in row["events"]]
        for row in raw["projects"]
    ]
    coverage = {str(t): union(ranks, raw["controls"], t) for t in (1, 5, 10)}
    alarm = alerts(raw, ranks)
    samples = sensitivity(ranks, 510102001 + j)
    for t, report in coverage.items():
        assert report["pairs"] == target["pairs"]
        assert report["inside"] == target["methods"]["inside"]["hit" + t]
    for name, counts in alarm.items():
        check = target["methods"][name]
        assert counts["alerts"] == check["alerts"]
        assert counts["actual"] == check["alerts"] - check["false"]
    for key, d in samples.items():
        assert abs(d["mean"] - target["diagnostics"]["macro"][key]["gap"]) < 1e-12
    return {
        "projects": sum(bool(project) for project in ranks),
        "events": sum(map(len, ranks)),
        "alerts": alarm,
        "sensitivity": samples,
        "coverage": coverage,
    }


if __name__ == "__main__":
    a, b, score = [json.loads(Path(k).read_bytes()) for k in sys.argv[1:]]
    print(
        json.dumps(
            [summary(x, score[j], j) for j, x in enumerate([a, b])],
            indent=2,
            sort_keys=True,
            allow_nan=False,
        )
    )
