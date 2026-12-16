"""Separate prediction error from sampling and replay already witnessed routes."""

import argparse
import json
from collections import defaultdict
from fractions import Fraction
from pathlib import Path
from statistics import mean

import numpy as np
import rtm_active_approval_structure as experiment
import rtm_approval_support_audit as exact
import rtm_effective_route_memory as routes
import rtm_learned_approval_support as support
import rtm_learned_staged_policy as stage
import rtm_parser_memory_holdout as holdout
import rtm_parser_query_supervision as selection
import rtm_query_memory_retest as retest
import torch
from rtm_staged_relation_prior import CELLS, MASKS

RUN = 656


def exact_prediction(weights, states, route, target, *, both):
    gate, known, seen = states[route]
    other = 1 - route
    other_gate, other_known, other_seen = states[other]
    total = yes = Fraction()
    for panel, probability in weights.items():
        family, change = exact.parameters(panel)
        if both:
            probability *= exact.projected(other_gate, other, family, change, other_known, other_seen)
        total += probability * exact.projected(gate, route, family, change, known, seen)
        yes += probability * exact.projected(gate, route, family, change, known, seen, target)
    assert total > 0
    return yes / total


def aggregate(rows, candidate):
    result = {}
    for key in ("all", "familiar", "novel", *experiment.PANELS):
        selected = [row for row in rows if key == "all" or row["panel"] == key or row["panel"].startswith(key + "/")]
        names = selected[0]["forecasts"]
        cases = len(selected)
        floor = mean(row["truth"] * (1 - row["truth"]) for row in selected)
        excess = {name: mean((row["forecasts"][name] - row["truth"])**2 for row in selected) for name in names}
        observed = {name: mean((row["forecasts"][name] - row["outcome"])**2 for row in selected) for name in names}
        expected = {name: floor + diff for name, diff in excess.items()}
        gaps = {}
        for control in selection.CONTROLS:
            loss_diff = observed[control] - observed["qwenJoint"]
            expected_diff = expected[control] - expected["qwenJoint"]
            residual = mean(2 * (row["outcome"] - row["truth"]) * (
                row["forecasts"]["qwenJoint"] - row["forecasts"][control]) for row in selected)
            assert abs(loss_diff - expected_diff - residual) <= 1e-12
            gaps[control] = {"observedGain": loss_diff, "expectedGain": expected_diff, "samplingResidual": residual,
                             "bothRoutesObservedGain": observed[f"both/{control}"] - observed[f"both/{candidate}"],
                             "bothRoutesExpectedGain": expected[f"both/{control}"] - expected[f"both/{candidate}"]}
        result[key] = {"cases": cases, "conditionalFloor": floor, "excessRisk": excess, "observedBrier": observed,
                       "expectedBrier": expected, "comparisons": gaps}
    return result


def numeric_prediction(models, weights, states, branch, target):
    gate, known, seen = states[branch]
    other = 1 - branch
    other_gate, other_known, other_seen = states[other]
    allowed = (MASKS & known) == seen
    remote = (MASKS & other_known) == other_seen
    own = models[branch][:, gate] * allowed
    conditioned = weights @ own
    updated = (weights * models[other][:, other_gate, remote].sum(axis=-1)) @ own
    return (float(conditioned @ CELLS[:, target] / conditioned.sum()),
            float(updated @ CELLS[:, target] / updated.sum()))


def evaluate(tape, offered, prior, candidate):
    namespace = tape["namespace"]
    assert tape["run"] == retest.RUN and namespace == retest.namespace(tape["split"]) and tape["selected"] == candidate
    holdout.verify_trials(tape, namespace, retest.TOOLS)
    verified = support.verified_calibration(tape, namespace, (holdout.PLANNER,))[holdout.PLANNER]
    names = (candidate, *selection.CONTROLS)
    panels, hypotheses = {}, {}
    for scope, evidence in verified.items():
        pairs = [(gate, branch, known, seen) for branch, records in enumerate(evidence) for gate, known, seen in records]
        panels[scope] = exact.posterior(pairs, False)
        hypotheses[scope] = {name: support.posterior(offered[name], prior, dict(enumerate(evidence))) for name in names}
    rows = []
    for row, archived in zip(tape["rows"], tape["forecasts"], strict=True):
        branch = row["effective"]["values"]["dispatch"]
        scope = row["effective"]["request"]["scope_id"]
        exact_states, _ = routes.states(row["initial"], (row["preview"],), include_pool=False)
        other = 1 - branch
        gate, known, seen = exact_states[branch]
        other_gate = exact_states[other][0]
        target = row["query"]
        outcome = row["actual"]["values"]["parser"]
        assert gate == other_gate and not known & 1 << target
        truth = exact_prediction({row["panel"]: Fraction(1)}, exact_states, branch, target, both=False)
        assert truth == exact_prediction({row["panel"]: Fraction(1)}, exact_states, branch, target, both=True)
        assert not (truth == 0 and outcome == 1 or truth == 1 and outcome == 0)
        predicted = {name: archived[name] for name in (*names, "qwenJoint")}
        predicted["oraclePolicyBoth"] = float(exact_prediction(panels[scope], exact_states, branch, target, both=True))
        predicted["oraclePolicyLocal"] = float(exact_prediction(panels[scope], exact_states, branch, target, both=False))
        for name in names:
            prediction, both = numeric_prediction(offered[name], hypotheses[scope][name], exact_states, branch, target)
            assert abs(prediction - archived[name]) <= 1e-8
            predicted[f"both/{name}"] = both
        rows.append({"panel": row["panel"], "truth": float(truth), "outcome": outcome, "forecasts": predicted})
    return rows


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--history", type=Path, required=True)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--selection", type=Path, required=True)
    parser.add_argument("--tape", type=Path, required=True, action="append")
    args = parser.parse_args()
    torch.set_num_threads(1)
    source = experiment.calibration_source(args.source)
    offered, prior, _ = selection.models(stage.load_archive(args.history), source)
    candidate, seal = retest.model_choice(args)
    tapes = [stage.load_archive(path) for path in args.tape]
    assert len(tapes) == 2 and {tape["split"] for tape in tapes} == set(retest.SPLITS)
    assert all(tape["selectionSha256"] == seal for tape in tapes)
    rows = [row for tape in tapes for row in evaluate(tape, offered, prior, candidate)]
    print(json.dumps({"run": RUN, "selectionSha256": seal, "candidate": candidate,
                      "forecastSeals": {tape["split"]: tape["forecastSeal"] for tape in tapes},
                      "cases": len(rows), "risk": aggregate(rows, candidate)}, sort_keys=True, indent=2))
