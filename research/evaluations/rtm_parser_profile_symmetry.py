"""Share relationship coefficients across equivalent approval and parser profiles."""

import argparse
import json
from collections import defaultdict
from functools import partial
from hashlib import sha256
from pathlib import Path
from statistics import mean

import numpy as np
import rtm_approval_coverage as coverage
import rtm_inferred_parser_support as inferred
import rtm_learned_staged_policy as stage
import rtm_parser_query_supervision as selection
import rtm_parser_topology_expert as topology
import rtm_query_memory_retest as retest
import rtm_route_structure_revision as revision
import torch

RUN = 659
SHARED = "profileSymmetric"
EXPERT = "familiarProfileSymmetric"
CANDIDATES = (SHARED, EXPERT)


def symmetric_features():
    features = inferred.covariates()
    orders = tuple(tuple(point ^ flip for point in order)
                   for order in ((0, 1, 2, 3), (0, 2, 1, 3)) for flip in range(4))
    remaps = [[revision.transform(mask, order, 0) for mask in range(16)] for order in orders]
    assert len({tuple(mapping) for mapping in remaps}) == 8
    averaged = np.mean([features[np.ix_(mapping, mapping)] for mapping in remaps], axis=0)
    unique = np.unique(averaged.reshape(256, features.shape[-1]), axis=1)
    result = unique / np.sqrt((unique**2).mean(axis=0))
    result = result.reshape(16, 16, -1)
    assert all(np.array_equal(result[np.ix_(mapping, mapping)], result) for mapping in remaps)
    assert np.allclose(result.reshape(256, -1).T @ result.reshape(256, -1) / 256, np.eye(result.shape[-1]))
    return result


def models(history, source):
    offered, prior, training = selection.models(
        history, source, extra_estimators={SHARED: partial(selection.fit_queries, features=symmetric_features)})
    offered[topology.EXPERT] = topology.expert_model(offered, selection.BLEND, prior)
    offered[EXPERT] = topology.expert_model(offered, SHARED, prior)
    return offered, prior, training


def choose(rows):
    reports = {name: {run: topology.summarize(records, challenger=name) for run, records in rows.items()}
               for name in CANDIDATES}
    gates = {name: {control: all(report["novel"]["expectedGains"][control] >= 0 for report in tapes.values())
                    and mean(report["all"]["expectedGains"][control] for report in tapes.values()) >= .003
                    for control in selection.CONTROLS} for name, tapes in reports.items()}
    selected = min((name for name in CANDIDATES if all(gates[name].values())), default=None,
                   key=lambda name: mean(data["all"]["expected"][name] for data in reports[name].values()))
    return reports, gates, selected


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--selection", type=Path, required=True)
    parser.add_argument("--history", type=Path, required=True)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--tape", type=Path, action="append", required=True)
    args = parser.parse_args()
    torch.set_num_threads(1)
    source = coverage.experiment.calibration_source(args.source)
    offered, prior, training = models(stage.load_archive(args.history), source)
    candidate, series_seal = retest.model_choice(args)
    assert candidate == selection.BLEND
    rows = defaultdict(list)
    fresh = set()
    hashes = {}
    for path in args.tape:
        tape = stage.load_archive(path)
        if tape["run"] == retest.RUN:
            assert tape["selectionSha256"] == series_seal and tape["split"] not in fresh
            fresh.add(tape["split"])
        rows[tape["run"]].extend(topology.capture_rows(tape, offered, prior, candidate, additional_arms=CANDIDATES))
        hashes[path.name] = sha256(path.read_bytes()).hexdigest()
    assert fresh == set(retest.SPLITS) and set(rows) == {coverage.REPLICATION_RUN, retest.RUN}
    assert [len(rows[run]) for run in (coverage.REPLICATION_RUN, retest.RUN)] == [512, 1024]
    reports, gates, selected = choose(rows)
    print(json.dumps({"run": RUN, "selected": selected, "gates": gates, "tapes": reports, "archives": hashes,
                      "previousSelectionSha256": series_seal, "features": symmetric_features().shape[-1],
                      "training": training["extraWeightFit"][SHARED]}, sort_keys=True, indent=2))
