"""Evaluate a separate chronological window of the public CI forecast."""

import argparse
from collections import defaultdict
import json
from math import ceil
from pathlib import Path
from random import Random
from statistics import mean

from rtm_ci_readiness import FOLLOWUP_END, ROOT, metrics, passes
from rtm_operations_fresh_replay import capture, evaluate


END = "2026-12-14T11:00:00Z"
DRAWS = 10_000


def exclude_previous():
    runs = set()
    for number in (223, 225, 238):
        recorded = json.loads((ROOT / f"rtm-autoresearch-{number}-evidence.json").read_text())
        runs.update(item["run"] for item in recorded["cases"])
    return runs


def direct_difference(rows):
    per_commit = defaultdict(list)
    for row in rows:
        difference = abs(row["rtm"] - row["actual"]) - abs(row["direct"] - row["actual"])
        per_commit[row["head"]].append(difference)
    values = [mean(per_commit[commit]) for commit in sorted(per_commit)]
    if not values:
        return {"commitWeightedDeltaSeconds": None, "bootstrap95Seconds": None, "superior": False}
    rng = Random(291)
    draws = sorted(mean(rng.choices(values, k=len(values))) for _ in range(DRAWS))
    interval = tuple(draws[ceil(DRAWS * fraction) - 1] for fraction in (.025, .975))
    return {"commitWeightedDeltaSeconds": mean(values), "bootstrap95Seconds": interval,
            "superior": len(values) >= 6 and interval[1] <= 0
            and mean(value for group in per_commit.values() for value in group) < 0}


def report(checkpoint, path):
    evidence = json.loads(path.read_text())
    assert evidence["begin"] == FOLLOWUP_END and evidence["end"] == END
    replay = evaluate(checkpoint, path)
    scored = replay["forecasts"]
    aggregate = metrics(scored)
    coverage = len(scored) / replay["captured"] if replay["captured"] else 0
    comparable = passes(aggregate, 12, 6) if scored else False
    return {**replay, **aggregate, "run": 291, "window": [FOLLOWUP_END, END], "coverage": coverage,
            "directComparison": direct_difference(scored), "approved_customer_cases": 0,
            "decision": "keep" if comparable and coverage >= .90 else "discard"}


def main():
    parser = argparse.ArgumentParser()
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--capture", action="store_true")
    mode.add_argument("--checkpoint", type=Path)
    parser.add_argument("--evidence", type=Path)
    args = parser.parse_args()
    if args.checkpoint and args.evidence is None:
        parser.error("--checkpoint requires --evidence")
    data = (capture(begin=FOLLOWUP_END, end=END, excluded_runs=exclude_previous()) if args.capture
            else report(args.checkpoint, args.evidence))
    print(json.dumps(data, indent=2))


if __name__ == "__main__":
    main()
