"""Compare expanded signed source memories on existing held parser executions."""

import argparse
import json
from collections import defaultdict
from functools import partial
from hashlib import sha256
from pathlib import Path
from statistics import mean

import numpy as np
import rtm_approval_coverage as coverage
import rtm_grouped_memory_training as grouped
import rtm_inferred_parser_support as inferred
import rtm_learned_staged_policy as stage
import rtm_parser_profile_symmetry as symmetry
import rtm_parser_query_supervision as selection
import rtm_parser_source_experience as experience
import rtm_parser_topology_expert as topology
import rtm_query_memory_retest as retest
import rtm_route_local_forecast as local
import torch

RUN = experience.RUN
UNTIED = "expandedProfileReadout"
SHARED = "expandedSymmetricReadout"
CANDIDATES = (UNTIED, SHARED)


def fit_expanded(observations, families, inclusion, *, features):
    regularization = .07 * 96 / len(observations)
    weights, fit = selection.fit_queries(observations, families, inclusion, features=features,
                                         regularization=regularization)
    return weights, fit | {"regularization": regularization}


def models(history, archive, source):
    signed = local.extract(history)
    expanded, provenance = experience.extract(archive)
    combined = {route: local.confirmed(signed[local.VERSIONS[0], route]) + new for route, new in expanded.items()}
    evidence = grouped.seal([history["evidenceSeal"], archive["evidenceSeal"]])
    supported = inferred.fit_support(combined, evidence)
    new, prior, training = inferred.candidate_arrays(
        supported, source, same_history_direct=True,
        extra_estimators={UNTIED: partial(fit_expanded, features=inferred.covariates),
                          SHARED: partial(fit_expanded, features=symmetry.symmetric_features)})
    earlier, earlier_prior, _ = selection.models(history, source)
    assert np.array_equal(earlier_prior, prior)
    new[selection.BLEND] = earlier[selection.BLEND]
    new[topology.EXPERT] = topology.expert_model(earlier, selection.BLEND, earlier_prior)
    return new, prior, training, provenance


def choose(rows):
    scored = {run: topology.summarize(cases, challenger=CANDIDATES[0]) for run, cases in rows.items()}
    for cohorts in scored.values():
        for group in cohorts.values():
            losses = group["expected"]
            del group["expectedGains"]
            group["expectedGainsByCandidate"] = {name: {arm: losses[arm] - losses[name] for arm in selection.CONTROLS}
                                                 for name in CANDIDATES}
    gates = {name: {arm: all(report["novel"]["expectedGainsByCandidate"][name][arm] >= 0 for report in scored.values())
                    and mean(report["all"]["expectedGainsByCandidate"][name][arm] for report in scored.values()) >= .003
                    for arm in selection.CONTROLS} for name in CANDIDATES}
    chosen = min((name for name in CANDIDATES if all(gates[name].values())), default=None,
                 key=lambda name: mean(report["all"]["expected"][name] for report in scored.values()))
    return chosen, gates, scored


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--selection", type=Path, required=True)
    parser.add_argument("--history", type=Path, required=True)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--expanded", type=Path, required=True)
    parser.add_argument("--tape", type=Path, action="append", required=True)
    args = parser.parse_args()
    torch.set_num_threads(1)
    earlier, seal = retest.model_choice(args)
    assert earlier == selection.BLEND
    source = coverage.experiment.calibration_source(args.source)
    offered, prior, training, provenance = models(stage.load_archive(args.history), stage.load_archive(args.expanded), source)
    records, hashes = defaultdict(list), {}
    splits = set()
    for path in args.tape:
        tape = stage.load_archive(path)
        run = tape["run"]
        if run == retest.RUN:
            assert tape["selectionSha256"] == seal and tape["split"] not in splits
            splits.add(tape["split"])
        else:
            assert run == coverage.REPLICATION_RUN and run not in records
        records[run].extend(topology.capture_rows(tape, offered, prior, earlier, additional_arms=CANDIDATES))
        hashes[path.name] = sha256(path.read_bytes()).hexdigest()
    assert splits == set(retest.SPLITS) and set(records) == {coverage.REPLICATION_RUN, retest.RUN}
    assert [len(records[run]) for run in (coverage.REPLICATION_RUN, retest.RUN)] == [512, 1024]
    chosen, gates, reports = choose(records)
    print(json.dumps({"run": RUN, "previousSelectionSha256": seal, "selected": chosen, "gates": gates,
                      "proceedToFreshTrial": chosen is not None, "tapes": reports, "archives": hashes,
                      "expandedSha256": sha256(args.expanded.read_bytes()).hexdigest(), "sourceExperience": provenance,
                      "trained": training}, sort_keys=True, indent=2))
