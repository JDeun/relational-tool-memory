"""Replay whether signed interventions can select a mixture of parser memories."""

import argparse
import json
from pathlib import Path

import numpy as np
import rtm_approval_coverage as coverage
import rtm_grouped_memory_training as grouped
import rtm_inferred_parser_support as inferred
import rtm_learned_approval_support as support
import rtm_learned_staged_policy as stage
import rtm_parser_memory_holdout as holdout
import torch

RUN = 649
LEARNED = inferred.ESTIMATOR
DIRECT = "sameHistoryDirect"
SIMPLE = "probabilityAverage"
MIXED = "evidenceMixture"
MIXTURES = {MIXED: (LEARNED, DIRECT), "threeWayMixture": (LEARNED, DIRECT, "inferredDirect")}


def score_archive(tape, source, offered, prior):
    namespace = tape["namespace"]
    if tape["run"] == holdout.RUN:
        assert namespace == holdout.NAMESPACE
        assert tape["forecastSeal"] == grouped.seal({"evidence": holdout.frozen_evidence(tape["rows"]),
                                                     "forecasts": tape["forecasts"]})
    else:
        assert tape["run"] == coverage.REPLICATION_RUN and namespace == coverage.REPLICATION_NAMESPACE
    observed = support.verified_calibration(tape, namespace, (holdout.PLANNER,))
    fitted = holdout.scoped_models(observed, source, offered, prior)
    posterior_weights = {}
    for name, choices in MIXTURES.items():
        families = {route: np.concatenate([offered[choice][route] for choice in choices]) for route in (0, 1)}
        weights = np.tile(prior / len(choices), len(choices))
        posterior_weights[name] = {}
        for scope, observations in observed[holdout.PLANNER].items():
            posterior = support.posterior(families, weights, dict(enumerate(observations)))
            posterior_weights[name][scope] = dict(zip(choices, posterior.reshape(len(choices), -1).sum(-1).tolist(), strict=True))
            for route, distribution in enumerate(fitted[holdout.PLANNER][scope]):
                distribution[name] = np.einsum("h,hgm->gm", posterior, families[route])

    rows = tape["rows"]
    for row in rows:
        for item in (*row["initial"], row["effective"], row["preview"]):
            support.verified_parser(item, row["transport"], namespace)
    forecasts = holdout.numeric_forecasts(rows, fitted)
    truth, _ = support.confirm_outcomes(tape, namespace, {holdout.PLANNER: forecasts}, fitted)
    for row in forecasts:
        row[SIMPLE] = (row[LEARNED] + row[DIRECT]) / 2
    results = support.summarize(rows, {holdout.PLANNER: forecasts}, truth, challenger=MIXED)[holdout.PLANNER]
    selected = (LEARNED, DIRECT, SIMPLE, MIXED, "threeWayMixture", "inferredDirect")
    results["brier"] = {name: results["brier"][name] for name in selected}
    results["panelBrier"] = {panel: {name: losses[name] for name in selected}
                             for panel, losses in results["panelBrier"].items()}
    results["pairedGains"] = {name: gains for name, gains in results["pairedGains"].items() if name in selected}
    results["gates"] = {name: results["brier"][MIXED] <= results["brier"][name] for name in (LEARNED, DIRECT, SIMPLE)}
    results["posteriorWeights"] = posterior_weights
    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--history", type=Path, required=True)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--tape", type=Path, required=True, action="append")
    args = parser.parse_args()
    torch.set_num_threads(1)
    source = coverage.experiment.calibration_source(args.source)
    offered, prior, _ = inferred.candidates(stage.load_archive(args.history), source, same_history_direct=True)
    reports = {}
    for path in args.tape:
        tape = stage.load_archive(path)
        reports[tape["run"]] = score_archive(tape, source, offered, prior)
    assert set(reports) == {coverage.REPLICATION_RUN, holdout.RUN}
    accepted = all(all(report["gates"].values()) for report in reports.values())
    print(json.dumps({"run": RUN, "proceedToFreshPhysicalTrial": accepted, "tapes": reports}, indent=2, sort_keys=True))
