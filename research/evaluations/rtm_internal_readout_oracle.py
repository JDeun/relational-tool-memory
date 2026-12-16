"""Compute the conditional Brier floor of the registered parser generator."""

import argparse
from collections import defaultdict
from pathlib import Path
from statistics import fmean

import rtm_active_approval_structure as experiment
import rtm_fresh_backbone_trial as fresh
import rtm_product_revision_prospective as trial
import rtm_route_local_forecast as local
from rtm_internal_readout import print_report

from rtm_model.revision_evidence import digest
from rtm_model.revision_memory import RevisionWeights


def oracle_probability(gate, route, target, state, group, episode):
    family, change = divmod(group, len(experiment.revision.PANELS))
    masks = local.catalog()[gate][family]
    known, seen = state
    assert not known & (1 << target)
    points = [point for point in range(4) if known & (1 << point)]
    tool = experiment.coordinates(episode)[3]
    responses = {point: tuple(trial.fixture.parser(tool, strict, True, episode * 256 + point)
                              for strict in (False, True)) for point in (*points, target)}
    match, total = 0, 0
    for mask in masks:
        mass = local.weight(gate, mask, route) if change != 3 else 1
        if change == 1:
            mask ^= 15
        elif change == 2:
            mask = experiment.revision.transform(mask, (1, 0, 2, 3), 0)
        if all(responses[point][(mask >> point) & 1] == ((seen >> point) & 1) for point in points):
            total += mass
            match += mass * responses[target][(mask >> target) & 1]
    assert total > 0
    return match / total


def measure(path, weights):
    archive = fresh.read(path)
    sealed = archive["sealed"]
    assert digest(sealed) == archive["seal"]
    evidence = sealed["prepared"]["evidence"] if "prepared" in sealed else sealed
    trial.select_fixture(evidence["run"])
    cases = fresh.signed_cases(evidence, weights)
    exact = {case["attempt"]: sum(case["masses"][1::2]) for case in cases}
    corrected = sealed.get("controls", {}).get("correctedExact")
    corrected_by_attempt = dict(zip(exact, corrected, strict=True)) if corrected is not None else {}
    known = defaultdict(list)
    floors, corrected_gaps = [], []
    for entry in evidence["scopes"]:
        meta, group = entry["meta"], entry["group"]
        for row in entry["rows"]:
            query, target = row["query"], row["target"]
            gate, route, states = trial.verified_pair(query["current"], meta, query["instance"], query["attempt"],
                                                     trial.fixture.after, target)
            optimum = oracle_probability(gate, route, target, states[route], group, row["episode"])
            gap = (optimum - exact[query["attempt"]]) ** 2
            floors.append(optimum * (1 - optimum))
            known[experiment.PANELS[group]].append(gap)
            if corrected_by_attempt:
                corrected_gaps.append((optimum - corrected_by_attempt[query["attempt"]]) ** 2)
    changes = [loss for values in known.values() for loss in values]
    assert len(changes) == len(cases) == 1024
    result = {"run": evidence["run"], "inputSeal": archive["seal"], "cases": len(cases),
              "expectedBayesBrier": fmean(floors), "expectedGainCeiling": fmean(changes),
              "expectedGainCeilingByPanel": {name: fmean(values) for name, values in known.items()}}
    if corrected_gaps:
        result["expectedGainCeilingAfterCorrection"] = fmean(corrected_gaps)
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--revision-weights", type=Path, required=True)
    parser.add_argument("--archives", type=Path, nargs="+", required=True)
    args = parser.parse_args()
    weights = RevisionWeights.load(args.revision_weights)
    print_report({"run": 681, "cohorts": [measure(path, weights) for path in args.archives]})
