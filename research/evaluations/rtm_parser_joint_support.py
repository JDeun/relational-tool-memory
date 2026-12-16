"""Keep signed parser support hypotheses through scope and request conditioning."""

import argparse
import json
from hashlib import sha256
from pathlib import Path
from statistics import mean

import numpy as np
import rtm_approval_coverage as coverage
import rtm_effective_route_memory as routes
import rtm_inferred_parser_support as inferred
import rtm_learned_approval_support as support
import rtm_learned_staged_policy as stage
import rtm_parser_memory_holdout as holdout
import rtm_parser_query_supervision as selection
import rtm_parser_topology_expert as topology
import rtm_query_memory_retest as retest
import rtm_route_local_forecast as local
import rtm_route_structure_revision as revision
import torch

RUN = 658
ARMS = (*selection.CONTROLS, topology.EXPERT)
TRANSFORMS = np.argsort([[revision.transform(int(mask), order, invert) for mask in support.MASKS]
                         for order, invert in revision.TRANSFORMS])


def conditional(weights, admitted):
    weighted = weights * admitted
    totals = weighted.sum(-1, keepdims=True)
    normalized = np.divide(weighted, totals, out=np.full_like(weighted, 1 / 16), where=totals != 0)
    normalized[:, 0] = 1 / 16
    return (1 - inferred.FLOOR) * normalized + inferred.FLOOR / 16


def distributions(arm, route_weights, membership):
    uniform, empirical, trained, frozen = route_weights
    groups = []
    for familiar, compatible in ((True, membership), (False, ~membership)):
        diffuse = conditional(uniform, compatible)
        if arm == topology.EXPERT and familiar:
            mass = (conditional(trained, compatible) + conditional(frozen, compatible)) / 2
        else:
            mass = diffuse if arm == "inferredDirect" else conditional(empirical, compatible)
        groups.extend((mass[:, :, TRANSFORMS], diffuse[:, :, None, :]))
    groups.append(np.full((*membership.shape[:2], 1, 16), 1 / 16))
    values = np.concatenate(groups, axis=2)
    assert values.shape[2] == 2 * (len(TRANSFORMS) + 1) + 1
    assert np.max(np.abs(values.sum(-1) - 1)) < 1e-12
    return values.transpose(1, 3, 0, 2).copy()


def history_arrays(history, source):
    samples, families, members, posterior, inclusion, _ = inferred.history_fit(history)
    available = posterior > 0
    membership = np.ones((int(available.sum()), 16, 16), dtype=bool)
    membership[:, 1:] = members[available][:, families]
    weights = {}
    for route, observations in samples.items():
        trained, _ = selection.fit_queries(observations, families, inclusion)
        weights[route] = (support.UNIFORM, local.direct(observations), trained, source[route]["forecastTrained"])
    return weights, membership, posterior[available]


def records(tape, averaged, prior, candidate):
    reference = topology.capture_rows(tape, averaged, prior, candidate)
    observed = support.verified_calibration(tape, tape["namespace"], (holdout.PLANNER,))[holdout.PLANNER]
    requests = []
    for row in tape["rows"]:
        identifier = row["effective"]["request"]["scope_id"]
        branch = row["effective"]["values"]["dispatch"]
        states, _ = routes.states(row["initial"], (row["preview"],), include_pool=False)
        gate, known, seen = states[branch]
        bit = 1 << row["query"]
        assert not known & bit
        other = (1 - branch, *states[1 - branch])
        requests.append((identifier, (branch, gate, known, seen), other, (branch, gate, known | bit, seen | bit)))
    return observed, requests, reference


def accumulate(block, support_prior, change_prior, tapes, totals):
    cached = {}

    def project(observation):
        if observation not in cached:
            route, gate, known, seen = observation
            selected = (support.MASKS & known) == seen
            cached[observation] = block[route][gate, selected].sum(axis=0)
        return cached[observation]

    for index, (observed, requests, _) in enumerate(tapes):
        raw_priors = {}
        for scope, lanes in observed.items():
            posterior = support_prior[:, None] * change_prior
            for route, rows in enumerate(lanes):
                for state in rows:
                    posterior *= project((route, *state))
            raw_priors[scope] = posterior
        for row, (scope, own, remote, success) in enumerate(requests):
            mass = raw_priors[scope] * project(remote)
            totals[index][0, row] += np.einsum("sh,sh->", mass, project(own))
            totals[index][1, row] += np.einsum("sh,sh->", mass, project(success))


def forecasts(arm, weights, membership, historical, prior, tapes, averaged):
    sums = [np.zeros((2, len(requests))) for _, requests, _ in tapes]
    marginal = {route: np.zeros_like(averaged[arm][route]) for route in weights}
    for start in range(0, len(historical), 128):
        section = slice(start, start + 128)
        block = {route: distributions(arm, route_weights, membership[section]) for route, route_weights in weights.items()}
        for route, values in block.items():
            marginal[route] += np.einsum("gmsj,s->jgm", values, historical[section])
        accumulate(block, historical[section], prior, tapes, sums)

    baseline = [np.zeros_like(tally) for tally in sums]
    assert all(np.max(np.abs(values - averaged[arm][route])) <= 1e-10 for route, values in marginal.items())
    accumulate({route: a.transpose(1, 2, 0)[:, :, None, :] for route, a in marginal.items()},
               np.ones(1), prior, tapes, baseline)
    for values, (_, _, reference) in zip(baseline, tapes, strict=True):
        assert np.max(np.abs(values[1] / values[0] - [row["forecasts"][arm] for row in reference])) < 1e-10
    assert all((values[0] > 0).all() and (values[1] <= values[0]).all() for values in sums)
    return [values[1] / values[0] for values in sums]


def summarize(runs, tapes, predictions):
    rows = {}
    for index, (run, (_, _, reference)) in enumerate(zip(runs, tapes, strict=True)):
        for ordinal, row in enumerate(reference):
            arms = {key: row["forecasts"][key] for key in ARMS}
            arms.update({f"joint/{key}": float(predictions[key][index][ordinal]) for key in ARMS})
            single = dict(row, forecasts=arms)
            rows.setdefault(run, []).append(single)
    reports = {}
    for run, evidence in rows.items():
        report = topology.summarize(evidence)
        for metric in report.values():
            expected = metric["expected"]
            metric["jointGains"] = {key: expected[f"joint/{key}"] - expected[f"joint/{topology.EXPERT}"]
                                     for key in selection.CONTROLS}
            metric["retainedSupportGains"] = {key: expected[key] - expected[f"joint/{key}"] for key in ARMS}
        reports[run] = report
    return reports


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--selection", type=Path, required=True)
    parser.add_argument("--history", type=Path, required=True)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--tape", type=Path, action="append", required=True)
    args = parser.parse_args()
    torch.set_num_threads(1)
    source = coverage.experiment.calibration_source(args.source)
    history = stage.load_archive(args.history)
    averaged, prior, _ = selection.models(history, source)
    candidate, seal = retest.model_choice(args)
    assert candidate == selection.BLEND
    averaged[topology.EXPERT] = topology.expert_model(averaged, candidate, prior)
    weights, membership, historical = history_arrays(history, source)
    archive = [stage.load_archive(path) for path in args.tape]
    runs = [tape["run"] for tape in archive]
    assert len(runs) == 3 and runs.count(coverage.REPLICATION_RUN) == 1
    fresh = [tape for tape in archive if tape["run"] == retest.RUN]
    assert {tape["split"] for tape in fresh} == set(retest.SPLITS)
    assert all(tape["selectionSha256"] == seal for tape in fresh)
    tapes = [records(tape, averaged, prior, candidate) for tape in archive]
    predictions = {arm: forecasts(arm, weights, membership, historical, prior, tapes, averaged) for arm in ARMS}
    reports = summarize(runs, tapes, predictions)
    gates = {arm: all(report["novel"]["jointGains"][arm] >= 0 for report in reports.values())
             and mean(report["all"]["jointGains"][arm] for report in reports.values()) >= .003
             for arm in selection.CONTROLS}
    print(json.dumps({"run": RUN, "selectionSha256": seal, "candidate": candidate, "supportSets": len(historical),
                      "changesPerSet": len(prior), "additionalCalls": 0, "gates": gates,
                      "proceedToFreshTrial": all(gates.values()), "tapes": reports,
                      "archives": {path.name: sha256(path.read_bytes()).hexdigest() for path in args.tape}},
                     indent=2, sort_keys=True))
