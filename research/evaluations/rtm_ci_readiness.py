import argparse
from collections import defaultdict
import json
from pathlib import Path
from statistics import mean

from rtm_operations_fresh_replay import capture, evaluate


ROOT = Path(__file__).resolve().parents[1] / "results"
BEGIN, END = "2026-12-11T10:40:00Z", "2026-12-14T04:45:00Z"
ARMS = ("rtm", "direct", "recent")


def existing():
    evidence = json.loads((ROOT / "rtm-autoresearch-223-evidence.json").read_text())
    result = json.loads((ROOT / "rtm-autoresearch-223.json").read_text())
    return evidence, result


def mae(rows):
    return {name: mean(abs(row[name] - row["actual"]) for row in rows) if rows else None for name in ARMS}


def gate(metrics):
    return metrics["rtm"] <= 0.95 * metrics["recent"] and metrics["rtm"] - metrics["direct"] < 5


def score(previous, fresh):
    assert {row["run"] for row in previous["forecasts"]}.isdisjoint(row["run"] for row in fresh["forecasts"])
    rows = previous["forecasts"] + fresh["forecasts"]
    by_commit = defaultdict(list)
    for row in rows:
        by_commit[row["head"]].append(row)
    group_scores = [mae(group) for group in by_commit.values()]
    clustered = {name: mean(row[name] for row in group_scores) if group_scores else None for name in ARMS}
    overall = mae(rows)
    passed = len(rows) >= 12 and len(by_commit) >= 6 and gate(clustered) and gate(overall)
    return {"run": 225, "fresh": {**fresh, "run": 225}, "priorJobs": len(previous["forecasts"]),
            "jobs": len(rows), "uniqueCommits": len(by_commit), "maeSeconds": overall,
            "commitWeightedMaeSeconds": clustered, "decision": "keep" if passed else "discard"}


def main():
    parser = argparse.ArgumentParser()
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--capture", action="store_true")
    mode.add_argument("--checkpoint", type=Path)
    parser.add_argument("--evidence", type=Path)
    args = parser.parse_args()
    prior_evidence, prior_report = existing()
    if args.capture:
        report = capture(begin=BEGIN, end=END, excluded_runs={row["run"] for row in prior_evidence["cases"]})
    else:
        if not args.evidence:
            parser.error("--checkpoint requires --evidence")
        report = score(prior_report, evaluate(args.checkpoint, args.evidence))
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
