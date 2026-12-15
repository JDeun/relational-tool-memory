"""Verify the sealed prospective scoring and action bounds of R471–R473."""

import argparse
import json
from hashlib import sha256
from math import isclose
from pathlib import Path
from statistics import mean

from rtm_sparse_policy_transfer import DEVELOPMENT, RuleControls, world
from rtm_two_step_policy_transfer import summarize


def audit(report):
    run = report["run"]
    assert run in (471, 472, 473)
    rows = report["rows"]
    assert len({(row["group"], row["world"], row["target"]) for row in rows}) == len(rows) == 192
    sealed = [{key: value for key, value in row.items() if key != "labels"} for row in rows]
    assert sha256(json.dumps(sealed, sort_keys=True).encode()).hexdigest() == report["forecastCommitment"]
    field = {471: "predictions", 472: "forecasts", 473: "arms"}[run]
    collected = {name: [] for name in rows[0][field]}
    for row in rows:
        assert len(row["labels"]) == 3 and all(type(v) is int and v in (0, 1) for v in row["labels"])
        weights = row["weights"] if run == 472 else row["demand"]
        for name, arm in row[field].items():
            actions = arm["actions"] if run == 473 else [(arm["cell"], arm["observed"])]
            assert len(actions) == (2 if run == 473 else 1)
            seen = {0}
            for cell, outcome in actions:
                assert cell in row["approved"] and cell not in seen and any((cell ^ p).bit_count() == 1 for p in seen)
                assert outcome == row["labels"][cell - 1] == arm["probabilities"][cell - 1]
                seen.add(cell)
            assert all(0 <= p <= 1 for p in arm["probabilities"])
            score = sum(w * (p - y) ** 2 for w, p, y in zip(weights, arm["probabilities"], row["labels"], strict=True))
            collected[name].append(score)
    for name, values in collected.items():
        assert isclose(mean(values), report["scores"]["all"][name]["weighted"], abs_tol=1e-12, rel_tol=0)
    verified = {"run": run, "heldRequests": sum(len(row["labels"]) for row in rows),
                "verifiedForecastCommitment": True, "verifiedWeightedBrier": {k: mean(v) for k, v in collected.items()}}
    assert verified["heldRequests"] == report["heldRequests"] == 576
    if run == 473:
        rules = RuleControls([world("development", index) for index in range(DEVELOPMENT)])
        evidence = [{**row, "sources": tuple(map(tuple, row["sources"]))} for row in rows]
        _, oracle, gates = summarize(evidence, rules)
        assert oracle == report["oracleTerminalLoss"] and gates == report["gates"]
        verified["oracleGreedyHeadroom"] = mean(collected["greedy"]) - oracle
    return verified


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("reports", type=Path, nargs=3)
    args = parser.parse_args()
    print(json.dumps([audit(json.loads(path.read_text())) for path in args.reports], indent=2, sort_keys=True))
