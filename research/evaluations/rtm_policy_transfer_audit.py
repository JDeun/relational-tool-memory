"""Verify frozen forecasts and resample independent tool-policy worlds."""

import argparse
import json
from hashlib import sha256
from math import isclose
from pathlib import Path
from random import Random
from statistics import mean

CONTROLS = ("events", "factored_rule", "previous", "pairs_raw")
GROUPS = ("stable", "shifted")
REPLICATES = 10_000
SEED = 469


def verified_rows(report):
    rows = report["rows"]
    assert len(rows) == report["heldWorlds"] == 96
    assert len({(row["group"], row["world"]) for row in rows}) == len(rows)
    prospective = [{key: value for key, value in row.items() if key not in {"labels", "scores"}} for row in rows]
    assert sha256(json.dumps(prospective, sort_keys=True).encode()).hexdigest() == report["forecastCommitment"]
    assert sum(len(row["labels"]) for row in rows) == report["heldRequests"] == 480
    for row in rows:
        assert all(type(label) is int and label in (0, 1) for label in row["labels"])
        assert len({tuple(item) for item in row["inputs"]}) == len(row["labels"]) == len(row["inputs"])
        for model, probabilities in row["probabilities"].items():
            assert all(0 <= p <= 1 for p in probabilities)
            loss = mean((p - y) ** 2 for p, y in zip(probabilities, row["labels"], strict=True))
            assert isclose(loss, row["scores"][model], abs_tol=1e-12, rel_tol=0)
    return rows


def audit(report):
    rows = verified_rows(report)
    scores = {group: [tuple(row["scores"][model] - row["scores"]["pairs"] for model in CONTROLS)
                      for row in rows if row["group"] == group] for group in GROUPS}
    assert all(len(values) == 48 for values in scores.values())
    rng = Random(SEED)
    draws = {group: [[] for _ in CONTROLS] for group in ("all", *GROUPS)}
    for _ in range(REPLICATES):
        sampled = {group: rng.choices(values, k=len(values)) for group, values in scores.items()}
        sampled["all"] = [row for group in GROUPS for row in sampled[group]]
        for group, values in sampled.items():
            for series, column in zip(draws[group], zip(*values, strict=True), strict=True):
                series.append(sum(column) / len(column))
    scores["all"] = [row for group in GROUPS for row in scores[group]]
    bounds = {}
    for group, values in scores.items():
        bounds[group] = {}
        for i, name in enumerate(CONTROLS):
            distribution = sorted(draws[group][i])
            bounds[group][name] = {"gain": mean(row[i] for row in values),
                                   "lower": distribution[int(.025 * REPLICATES)],
                                   "upper": distribution[int(.975 * REPLICATES) - 1]}
    return {"run": report["run"], "forecastCommitmentVerified": True, "worlds": len(rows), "bounds": bounds}


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("reports", type=Path, nargs=2)
    args = parser.parse_args()
    print(json.dumps({"run": 469, "seed": SEED, "replicates": REPLICATES,
                      "studies": [audit(json.loads(path.read_text())) for path in args.reports]}, indent=2, sort_keys=True))
