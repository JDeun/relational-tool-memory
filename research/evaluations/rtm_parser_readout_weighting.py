"""Train readout weights on earlier signed tool results and score held records."""

import argparse
import json
from collections import defaultdict
from hashlib import sha256
from itertools import combinations
from pathlib import Path
from statistics import mean

import rtm_approval_coverage as coverage
import rtm_learned_staged_policy as stage
import rtm_parser_memory_holdout as holdout
import rtm_parser_profile_symmetry as symmetry
import rtm_parser_query_supervision as selection
import rtm_parser_topology_expert as topology
import rtm_query_memory_retest as retest
import torch

RUN = 660
ESTIMATORS = (symmetry.SHARED, symmetry.EXPERT, topology.DIRECT)
DYNAMIC = "signedEvidenceWeighting"
CONSTANT = "constantWeighting"
DEVELOPMENT = (coverage.RUN, holdout.RUN)
HELD = (coverage.REPLICATION_RUN, retest.RUN)


def inputs(rows, *, dynamic):
    forecasts = torch.tensor([[row["forecasts"][name] for name in ESTIMATORS] for row in rows], dtype=torch.float64)
    features = [torch.ones(len(rows), dtype=torch.float64)]
    if dynamic:
        features.extend((forecasts[:, left] - forecasts[:, right]).abs() for left, right in combinations(range(3), 2))
        features.extend((forecasts - .5).abs().T)
    return forecasts, torch.stack(features, dim=1)


def fit(rows, *, dynamic):
    forecasts, features = inputs(rows, dynamic=dynamic)
    target = torch.tensor([row["outcome"] for row in rows], dtype=torch.float64)
    coefficients = torch.nn.Parameter(torch.zeros((features.shape[-1], forecasts.shape[-1]), dtype=torch.float64))
    optimizer = torch.optim.LBFGS([coefficients], max_iter=100, line_search_fn="strong_wolfe",
                                  tolerance_grad=1e-10, tolerance_change=1e-13)

    def objective():
        optimizer.zero_grad()
        probability = ((features @ coefficients).softmax(dim=-1) * forecasts).sum(dim=-1)
        brier = (probability - target).square().mean()
        loss = brier + .02 * coefficients.square().sum() / 2
        loss.backward()
        return loss

    initial = float(objective().detach())
    optimizer.step(objective)
    fitted = float(objective().detach())
    assert torch.isfinite(coefficients).all() and fitted <= initial
    return coefficients.detach(), {"initialLoss": initial, "fittedLoss": fitted, "cases": len(target),
                                   "coefficients": coefficients.detach().tolist()}


def predict(rows, coefficients, *, dynamic):
    forecasts, features = inputs(rows, dynamic=dynamic)
    weights = (features @ coefficients).softmax(dim=-1)
    probabilities = (weights * forecasts).sum(-1)
    assert torch.all(0 <= probabilities) and torch.all(probabilities <= 1)
    return probabilities.tolist(), weights.mean(dim=0).tolist()


def evaluate(rows):
    development = [row for run in DEVELOPMENT for row in rows[run]]
    dynamic, trained = fit(development, dynamic=True)
    constant, static = fit(development, dynamic=False)
    reports = {}
    for run in HELD:
        records = rows[run]
        predicted, dynamic_mean = predict(records, dynamic, dynamic=True)
        unchanged, constant_mean = predict(records, constant, dynamic=False)
        scored = [dict(row, forecasts=row["forecasts"] | {DYNAMIC: probability, CONSTANT: baseline})
                  for row, probability, baseline in zip(records, predicted, unchanged, strict=True)]
        reports[run] = {"scores": topology.summarize(scored, challenger=DYNAMIC),
                        "meanWeights": {DYNAMIC: dict(zip(ESTIMATORS, dynamic_mean, strict=True)),
                                        CONSTANT: dict(zip(ESTIMATORS, constant_mean, strict=True))}}
    scores = [report["scores"] for report in reports.values()]
    gates = {arm: all(report["novel"]["expectedGains"][arm] >= 0 for report in scores)
             and mean(report["all"]["expectedGains"][arm] for report in scores) >= .003
             for arm in selection.CONTROLS}
    gates[CONSTANT] = mean(record["all"]["expected"][DYNAMIC] - record["all"]["expected"][CONSTANT]
                           for record in scores) < 0
    return reports, {DYNAMIC: trained, CONSTANT: static}, gates


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--selection", type=Path, required=True)
    parser.add_argument("--history", type=Path, required=True)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--tape", type=Path, action="append", required=True)
    args = parser.parse_args()
    torch.set_num_threads(1)
    source = coverage.experiment.calibration_source(args.source)
    offered, prior, _ = symmetry.models(stage.load_archive(args.history), source)
    candidate, seal = retest.model_choice(args)
    rows = defaultdict(list)
    splits = set()
    archives = {}
    for path in args.tape:
        tape = stage.load_archive(path)
        if tape["run"] == retest.RUN:
            assert tape["selectionSha256"] == seal and tape["split"] not in splits
            splits.add(tape["split"])
        else:
            assert tape["run"] in (*DEVELOPMENT, HELD[0]) and tape["run"] not in rows
        rows[tape["run"]].extend(topology.capture_rows(tape, offered, prior, candidate, additional_arms=symmetry.CANDIDATES))
        archives[path.name] = sha256(path.read_bytes()).hexdigest()
    assert splits == set(retest.SPLITS) and set(rows) == {*DEVELOPMENT, *HELD}
    assert [len(rows[run]) for run in (*DEVELOPMENT, *HELD)] == [512, 512, 512, 1024]
    reports, training, gates = evaluate(rows)
    print(json.dumps({"run": RUN, "previousSelectionSha256": seal, "training": training, "gates": gates,
                      "proceedToFreshTrial": all(gates.values()), "tapes": reports, "archives": archives}, sort_keys=True, indent=2))
