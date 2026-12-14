"""Replay event-time residual correction with matched direct and median controls."""

import argparse
from collections import defaultdict
from hashlib import sha256
import json
from math import ceil
from pathlib import Path
from random import Random
from statistics import mean, median


ARMS = ("rtm", "direct", "recent", "rollingRtm", "rollingDirect", "rollingMedian")
NEIGHBORS = 12
ROOT = Path(__file__).resolve().parents[1] / "results"


def load(predictions_path, evidence_path):
    predictions = json.loads(predictions_path.read_bytes())
    raw = evidence_path.read_bytes()
    assert predictions["evidenceSha256"] == sha256(raw).hexdigest()
    cases = {item["job"]: item for item in json.loads(raw)["cases"]}
    rows = []
    for row in predictions["forecasts"]:
        source = cases[row["job"]]
        assert all(row[key] == source[key] for key in ("job", "run", "head"))
        rows.append({**row, "forecastAt": source["forecast"]["as_of"], "end": source["end"]})
    assert len({row["job"] for row in rows}) == len(rows)
    return rows


def prior_cohort(history, row):
    selected = {}
    for previous in history:
        if previous["end"] >= row["forecastAt"]:
            break
        if previous["head"] != row["head"]:
            selected[previous["head"]] = previous
    return sorted(selected.values(), key=lambda item: (item["end"], item["job"]))[-NEIGHBORS:]


def calibrated(estimate, previous, arm):
    bias = median(record["actual"]-record[arm] for record in previous)
    return min(900, max(300, estimate+bias))


def errors(rows):
    each = {arm: mean(abs(row[arm]-row["actual"]) for row in rows) for arm in ARMS}
    groups = defaultdict(list)
    for row in rows:
        groups[row["head"]].append(row)
    grouped = {arm: mean(mean(abs(row[arm]-row["actual"]) for row in group)
                         for group in groups.values()) for arm in ARMS}
    return each, grouped


def interval(rows, selected, comparator):
    grouped = defaultdict(list)
    for row in rows:
        grouped[row["head"]].append(abs(row[selected]-row["actual"])-abs(row[comparator]-row["actual"]))
    values = [mean(grouped[key]) for key in sorted(grouped)]
    rng = Random(421)
    draws = sorted(mean(rng.choices(values, k=len(values))) for _ in range(10_000))
    lower, upper = (draws[ceil(len(draws)*probability)-1] for probability in (.025, .975))
    return {"meanSeconds": mean(values), "bootstrap95Seconds": [lower, upper]}


def run(current_path, evidence_path):
    earlier = load(ROOT / "rtm-autoresearch-291.json", ROOT / "rtm-autoresearch-291-evidence.json")
    current = load(current_path, evidence_path)
    assert max(row["end"] for row in earlier) < min(row["forecastAt"] for row in current)
    assert {row["run"] for row in earlier}.isdisjoint(row["run"] for row in current)
    history = sorted(earlier+current, key=lambda row: (row["end"], row["job"]))
    rows = []
    for row in current:
        previous = prior_cohort(history, row)
        if len(previous) < NEIGHBORS:
            continue
        rows.append({**row, "neighbors": [past["job"] for past in previous],
                     "rollingRtm": calibrated(row["rtm"], previous, "rtm"),
                     "rollingDirect": calibrated(row["direct"], previous, "direct"),
                     "rollingMedian": median(past["actual"] for past in previous)})
    assert len(rows) >= 12 and len({row["head"] for row in rows}) >= 6
    each, grouped = errors(rows)
    against = {arm: interval(rows, "rollingRtm", arm) for arm in ("rtm", "rollingDirect", "rollingMedian")}
    utility = (against["rtm"]["bootstrap95Seconds"][1] <= -5 and each["rtm"]-each["rollingRtm"] >= 5
               and against["rollingMedian"]["bootstrap95Seconds"][1] <= 5)
    learned_gain = (against["rollingDirect"]["bootstrap95Seconds"][1] <= -5
                    and each["rollingDirect"]-each["rollingRtm"] >= 5)
    return {"run": 421, "correctionCandidate": utility, "learnedGain": learned_gain,
            "heldOut": len(rows), "coverage": len(rows)/len(current), "uniqueCommits": len({row["head"] for row in rows}),
            "maeSeconds": each, "commitWeightedMaeSeconds": grouped, "comparisons": against,
            "inputSha256": {"latePredictions": sha256(current_path.read_bytes()).hexdigest(),
                            "lateEvidence": sha256(evidence_path.read_bytes()).hexdigest()},
            "approvedCustomerCases": 0, "forecasts": rows}


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--predictions", type=Path, required=True)
    parser.add_argument("--evidence", type=Path, required=True)
    args = parser.parse_args()
    print(json.dumps(run(args.predictions, args.evidence), indent=2, allow_nan=False))
