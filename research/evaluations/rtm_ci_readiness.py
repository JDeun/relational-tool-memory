import argparse
from collections import defaultdict
import json
from pathlib import Path
from statistics import mean

from rtm_operations_fresh_replay import capture, evaluate


ROOT = Path(__file__).resolve().parents[1] / "results"
BEGIN, END = "2026-12-11T10:40:00Z", "2026-12-14T04:45:00Z"
FOLLOWUP_END = "2026-12-14T05:28:00Z"
ARMS = ("rtm", "direct", "recent")


def existing():
    evidence = json.loads((ROOT / "rtm-autoresearch-223-evidence.json").read_text())
    result = json.loads((ROOT / "rtm-autoresearch-223.json").read_text())
    return evidence, result


def mae(rows):
    return {name: mean(abs(row[name] - row["actual"]) for row in rows) if rows else None for name in ARMS}


def gate(metrics):
    return metrics["rtm"] <= 0.95 * metrics["recent"] and metrics["rtm"] - metrics["direct"] < 5


def metrics(rows):
    assert len({row["run"] for row in rows}) == len(rows)
    by_commit = defaultdict(list)
    for row in rows:
        by_commit[row["head"]].append(row)
    group_scores = [mae(group) for group in by_commit.values()]
    clustered = {name: mean(row[name] for row in group_scores) if group_scores else None for name in ARMS}
    return {"jobs": len(rows), "uniqueCommits": len(by_commit), "maeSeconds": mae(rows), "commitWeightedMaeSeconds": clustered}


def passes(report, jobs, commits):
    return (report["jobs"] >= jobs and report["uniqueCommits"] >= commits
            and gate(report["maeSeconds"]) and gate(report["commitWeightedMaeSeconds"]))


def score(previous, fresh, *, followup=False):
    overall = metrics(previous + fresh["forecasts"])
    run = 238 if followup else 225
    report = {"run": run, "fresh": {**fresh, "run": run}, "priorJobs": len(previous), **overall}
    if followup:
        latest = metrics(fresh["forecasts"])
        report["independentWindow"] = latest
        success = passes(latest, 6, 3) and passes(overall, 20, 12)
    else:
        success = passes(overall, 12, 6)
    return {**report, "decision": "keep" if success else "discard"}


def main():
    parser = argparse.ArgumentParser()
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--capture", action="store_true")
    mode.add_argument("--checkpoint", type=Path)
    parser.add_argument("--evidence", type=Path)
    parser.add_argument("--followup", action="store_true")
    args = parser.parse_args()
    prior_evidence, prior_report = existing()
    earlier = prior_report["forecasts"]
    excluded = {row["run"] for row in prior_evidence["cases"]}
    if args.followup:
        parent = (ROOT / "rtm-autoresearch-225")
        earlier = earlier + json.loads(parent.with_suffix(".json").read_text())["fresh"]["forecasts"]
        evidence = json.loads(parent.with_name(parent.name + "-evidence.json").read_text())
        excluded.update(row["run"] for row in evidence["cases"])
    if args.capture:
        begin, end = (END, FOLLOWUP_END) if args.followup else (BEGIN, END)
        report = capture(begin=begin, end=end, excluded_runs=excluded)
    else:
        if not args.evidence:
            parser.error("--checkpoint requires --evidence")
        report = score(earlier, evaluate(args.checkpoint, args.evidence), followup=args.followup)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
