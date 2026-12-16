"""Diagnose expanded parser memories with partially disclosed policy hypotheses."""

import argparse
import json
from collections import defaultdict
from hashlib import sha256
from pathlib import Path
from statistics import mean

import numpy as np
import rtm_active_approval_structure as experiment
import rtm_approval_coverage as coverage
import rtm_effective_route_memory as routes
import rtm_learned_approval_support as support
import rtm_learned_staged_policy as stage
import rtm_parser_memory_holdout as holdout
import rtm_parser_query_supervision as selection
import rtm_parser_source_transfer as transfer
import rtm_parser_topology_expert as topology
import rtm_query_memory_regret as regret
import rtm_query_memory_retest as retest
import rtm_route_structure_revision as revision
import torch

RUN = 663
MODES = ("unchanged", "supportKnown", "revisionKnown", "supportAndRevisionKnown")
ARMS = (*selection.CONTROLS, *transfer.CANDIDATES)
FAMILY_SIZE = len(revision.TRANSFORMS) + 1
CHANGES = {"retained": revision.TRANSFORMS.index((revision.IDENTITY, 0)),
           "inverted": revision.TRANSFORMS.index((revision.IDENTITY, 15)),
           "rebound": experiment.REBIND, "independent": FAMILY_SIZE - 1}


def admitted(panel, mode):
    family, revision_case = panel.split("/")
    indices = np.arange(2 * FAMILY_SIZE + 1)
    known_support = indices // FAMILY_SIZE == int(family == "novel")
    known_revision = (indices < 2 * FAMILY_SIZE) & (indices % FAMILY_SIZE == CHANGES[revision_case])
    return {"unchanged": np.ones_like(indices, dtype=bool), "supportKnown": known_support,
            "revisionKnown": known_revision, "supportAndRevisionKnown": known_support & known_revision}[mode]


def hypotheses(offered, prior, observed, scope_panels):
    assert len(prior) == 2 * FAMILY_SIZE + 1 and len(scope_panels) == len(observed)
    scoped = {}
    for scope, evidence in observed.items():
        modes = {}
        scoped[scope] = modes
        for mode in MODES:
            mask = admitted(scope_panels[scope], mode)
            current_prior = support.normalize(prior[mask])
            modes[mode] = {}
            for arm in ARMS:
                models = {route: values[mask] for route, values in offered[arm].items()}
                posterior = support.posterior(models, current_prior, dict(enumerate(evidence)))
                modes[mode][arm] = models, posterior
    return scoped


def evaluate(tape, offered, prior, reference):
    rows = tape["rows"]
    observed = support.verified_calibration(tape, tape["namespace"], (holdout.PLANNER,))[holdout.PLANNER]
    scope_panels = defaultdict(set)
    for row in rows:
        scope_panels[row["effective"]["request"]["scope_id"]].add(row["panel"])
    panels = {key: next(iter(values)) for key, values in scope_panels.items() if len(values) == 1}
    scoped = hypotheses(offered, prior, observed, panels)
    evaluated = []
    for row, expected in zip(rows, reference, strict=True):
        target = row["query"]
        branch = row["effective"]["values"]["dispatch"]
        scope = row["effective"]["request"]["scope_id"]
        states, _ = routes.states(row["initial"], (row["preview"],), include_pool=False)
        forecasts = {mode: {arm: regret.numeric_prediction(model, posterior, states, branch, target)[1]
                            for arm, (model, posterior) in scoped[scope][mode].items()} for mode in MODES}
        assert all(abs(forecasts["unchanged"][arm] - expected["forecasts"][arm]) <= 1e-12 for arm in ARMS)
        evaluated.append({"panel": row["panel"], "truth": expected["truth"], "forecasts": forecasts})
    return evaluated


def summarize(rows):
    reports = {}
    for cohort in ("all", "familiar", "novel", *experiment.PANELS):
        selected = [row for row in rows if cohort == "all" or row["panel"] == cohort or row["panel"].startswith(cohort + "/")]
        floor = mean(row["truth"] * (1 - row["truth"]) for row in selected)
        errors = {mode: {arm: mean((row["forecasts"][mode][arm] - row["truth"])**2 for row in selected)
                         for arm in ARMS} for mode in MODES}
        differences = {mode: {name: {arm: errors[mode][arm] - errors[mode][name] for arm in selection.CONTROLS}
                              for name in transfer.CANDIDATES} for mode in MODES}
        gains = {mode: {arm: errors["unchanged"][arm] - errors[mode][arm] for arm in ARMS} for mode in MODES[1:]}
        reports[cohort] = {"cases": len(selected), "conditionalBrierFloor": floor, "excessBrier": errors,
                           "gainWithKnownHypothesis": gains, "learnedGainsRelativeToControls": differences}
    return reports


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--selection", type=Path, required=True)
    parser.add_argument("--history", type=Path, required=True)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--expanded", type=Path, required=True)
    parser.add_argument("--registered", type=Path, required=True)
    parser.add_argument("--tape", type=Path, action="append", required=True)
    args = parser.parse_args()
    torch.set_num_threads(1)
    earlier, seal = retest.model_choice(args)
    registration = json.loads(args.registered.read_bytes())
    assert registration["run"] == transfer.RUN and registration["previousSelectionSha256"] == seal
    assert registration["expandedSha256"] == sha256(args.expanded.read_bytes()).hexdigest()
    assert registration["archives"] == {path.name: sha256(path.read_bytes()).hexdigest() for path in args.tape}
    source = coverage.experiment.calibration_source(args.source)
    offered, prior, training, provenance = transfer.models(stage.load_archive(args.history), stage.load_archive(args.expanded), source)
    assert training["historySeal"] == registration["trained"]["historySeal"]
    references, records = defaultdict(list), defaultdict(list)
    for path in args.tape:
        tape = stage.load_archive(path)
        run = tape["run"]
        reference = topology.capture_rows(tape, offered, prior, earlier, additional_arms=transfer.CANDIDATES)
        references[run].extend(reference)
        records[run].extend(evaluate(tape, offered, prior, reference))
    chosen, gates, reproduced = transfer.choose(references)
    assert chosen == registration["selected"] and gates == registration["gates"]
    for run, cohorts in reproduced.items():
        for cohort, report in cohorts.items():
            expected = registration["tapes"][str(run)][cohort]["expected"]
            assert all(abs(loss - expected[arm]) <= 1e-10 for arm, loss in report["expected"].items())
    reports = {run: summarize(rows) for run, rows in records.items()}
    print(json.dumps({"run": RUN, "registrationSha256": sha256(args.registered.read_bytes()).hexdigest(),
                      "sourceExperience": provenance, "additionalPhysicalCalls": 0, "tapes": reports}, sort_keys=True, indent=2))
