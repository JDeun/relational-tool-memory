"""Replay using learned weights only in the hypotheses supported by past experience."""

import argparse
import json
from collections import defaultdict
from fractions import Fraction
from pathlib import Path
from statistics import mean

import numpy as np
import rtm_active_approval_structure as experiment
import rtm_approval_coverage as coverage
import rtm_learned_approval_support as support
import rtm_learned_staged_policy as stage
import rtm_effective_route_memory as routes
import rtm_parser_memory_holdout as holdout
import rtm_parser_query_supervision as selection
import rtm_query_memory_regret as regret
import rtm_query_memory_retest as retest
import torch

RUN = 657
EXPERT = "topologyExpert"
DIRECT = "sameHistoryDirect"


def expert_model(offered, candidate, prior):
    size = len(experiment.prior_weights())
    assert len(prior) == 2 * size + 1
    result = {route: np.concatenate((offered[candidate][route][:size], offered[DIRECT][route][size:]))
              for route in (0, 1)}
    assert all(np.allclose(distributions.sum(-1), 1) for distributions in result.values())
    return result


def capture_rows(tape, offered, prior, candidate):
    run, namespace = tape["run"], tape["namespace"]
    if run == coverage.REPLICATION_RUN:
        assert namespace == coverage.REPLICATION_NAMESPACE
    else:
        assert run == retest.RUN and namespace == retest.namespace(tape["split"]) and tape["selected"] == candidate
        holdout.verify_trials(tape, namespace, retest.TOOLS)
    observations = support.verified_calibration(tape, namespace, (holdout.PLANNER,))[holdout.PLANNER]
    names = (*selection.CONTROLS, candidate, EXPERT)
    posterior = {scope: {arm: support.posterior(offered[arm], prior, dict(enumerate(evidence))) for arm in names}
                 for scope, evidence in observations.items()}
    results = []
    for row in tape["rows"]:
        for item in (*row["initial"], row["effective"], row["preview"], row["actual"]):
            support.verified_parser(item, row["transport"], namespace)
        branch = row["effective"]["values"]["dispatch"]
        key = row["effective"]["request"]["scope_id"]
        states, _ = routes.states(row["initial"], (row["preview"],), include_pool=False)
        truth = float(regret.exact_prediction({row["panel"]: Fraction(1)}, states, branch, row["query"], both=True))
        predictions = {arm: regret.numeric_prediction(offered[arm], posterior[key][arm], states, branch, row["query"])[1]
                       for arm in names}
        results.append({"panel": row["panel"], "truth": truth, "outcome": row["actual"]["values"]["parser"],
                        "forecasts": predictions})
    return results


def summarize(rows):
    results = {}
    for label in ("all", "novel", "familiar"):
        current = [row for row in rows if label == "all" or row["panel"].startswith(label + "/")]
        expected = {name: mean(row["truth"] * (1 - row["truth"]) + (row["forecasts"][name] - row["truth"])**2
                               for row in current) for name in current[0]["forecasts"]}
        observed = {name: mean((row["forecasts"][name] - row["outcome"])**2 for row in current)
                    for name in current[0]["forecasts"]}
        results[label] = {"cases": len(current), "expected": expected, "observed": observed,
                          "expectedGains": {name: expected[name] - expected[EXPERT] for name in selection.CONTROLS}}
    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--selection", type=Path, required=True)
    parser.add_argument("--history", type=Path, required=True)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--tape", type=Path, action="append", required=True)
    args = parser.parse_args()
    torch.set_num_threads(1)
    source = experiment.calibration_source(args.source)
    offered, prior, _ = selection.models(stage.load_archive(args.history), source)
    candidate, seal = retest.model_choice(args)
    offered[EXPERT] = expert_model(offered, candidate, prior)
    rows = defaultdict(list)
    fresh = set()
    for path in args.tape:
        tape = stage.load_archive(path)
        if tape["run"] == retest.RUN:
            assert tape["selectionSha256"] == seal
            fresh.add(tape["split"])
        rows[tape["run"]].extend(capture_rows(tape, offered, prior, candidate))
    assert fresh == set(retest.SPLITS) and set(rows) == {coverage.REPLICATION_RUN, retest.RUN}
    assert [len(rows[run]) for run in (coverage.REPLICATION_RUN, retest.RUN)] == [512, 1024]
    reports = {run: summarize(records) for run, records in rows.items()}
    gates = {arm: all(data["novel"]["expectedGains"][arm] >= 0 for data in reports.values())
             and mean(data["all"]["expectedGains"][arm] for data in reports.values()) >= .003
             for arm in selection.CONTROLS}
    print(json.dumps({"run": RUN, "selected": candidate, "selectionSha256": seal, "gates": gates,
                      "proceedToFreshTrial": all(gates.values()), "tapes": reports}, indent=2, sort_keys=True))
