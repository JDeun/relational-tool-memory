"""Spend the same inspection budget across a whole stream without looking ahead."""

import json
from collections import defaultdict
from pathlib import Path
from statistics import fmean, median

import numpy as np
import rtm_probe_budget as budget
import torch


def plan(values, horizon=64, limit=32):
    prior = np.asarray(values)
    value = np.zeros((horizon + 1, limit + 1))
    costs = {}
    for n in range(1, horizon + 1):
        for k in range(1, min(limit, n) + 1):
            if n == k:
                value[n, k] = value[n - 1, k - 1] + prior.mean()
            else:
                buy = value[n - 1, k - 1] + prior
                wait = value[n - 1, k]
                value[n, k] = np.maximum(buy, wait).mean()
                costs[n, k] = float(wait - value[n - 1, k - 1])
                assert prior.min() - 1e-12 <= costs[n, k] <= prior.max() + 1e-12
    return costs, value


def checks():
    costs, values = plan([0, 1], 3, 2)
    assert costs[2, 1] == 0.5 and costs[3, 1] == 0.75 and costs[3, 2] == 0.25
    assert values[3, 1] == 0.875 and values[3, 2] == 1.375
    costs, values = plan([0.25], 64, 32)
    assert values[64, 32] == 8 and all(c == 0.25 for c in costs.values())


def calibrate(weights):
    scores = defaultdict(list)
    for pair in (711, 713):
        for _, public, outcomes, _, _ in budget.streams(pair, weights):
            for k, values in budget.play(public, outcomes, "all", {})[-1].items():
                scores[k].extend(values)
    plans = {k: plan(v)[0] for k, v in scores.items()}
    thresholds = {k: median(v) for k, v in scores.items()}
    return plans, thresholds


def study():
    weights = budget.dr.RevisionWeights.load(budget.dr.plan.WEIGHTS)
    plans, thresholds = calibrate(weights)
    errors = defaultdict(lambda: defaultdict(list))
    for pair in (718, 720):
        for run, public, outcomes, labels, _ in budget.streams(pair, weights):
            for key, rule, costs in (
                ("pair", "gain", None),
                ("value", "gain", plans["gain"]),
                ("uncertain", "uncertainty", plans["uncertainty"]),
            ):
                p, buy, _ = budget.play(public, outcomes, rule, thresholds, costs=costs)
                if costs is not None:
                    selected = {i: outcomes[i] for i in range(64) if buy[i]}
                    replay, again, _ = budget.play(public, selected, rule, thresholds, costs=costs)
                    assert buy == again and torch.equal(p, replay)
                errors[str(run)][key].append(float((p - labels).square().mean()))
    reports = {run: {k: fmean(v) for k, v in data.items()} for run, data in errors.items()}
    reference = json.loads(Path("research/results/rtm-autoresearch-725-probe-budget.json").read_bytes())
    assert all(abs(row["pair"] - reference["scores"][key]["gain"]) < 1e-12 for key, row in reports.items())
    average = {k: fmean(row[k] for row in reports.values()) for k in ("pair", "value", "uncertain")}
    passed = all(
        average[k] - average["value"] >= 0.002 and min(row[k] - row["value"] for row in reports.values()) >= -0.0005
        for k in ("pair", "uncertain")
    )
    return {
        "run": 728,
        "cases": 4096,
        "inspections": 2048,
        "mean": average,
        "results": reports,
        "initialThreshold": {k: v[64, 32] for k, v in plans.items()},
        "replayPass": passed,
    }


if __name__ == "__main__":
    torch.set_num_threads(1)
    checks()
    budget.dr.print_report(study())
