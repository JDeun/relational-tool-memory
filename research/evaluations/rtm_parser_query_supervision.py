"""Choose a parser relationship readout using signed development archives."""

import argparse
import json
from hashlib import sha256
from pathlib import Path
from statistics import mean

import numpy as np
import rtm_approval_coverage as coverage
import rtm_grouped_memory_training as grouped
import rtm_inferred_parser_support as inferred
import rtm_learned_approval_support as support
import rtm_learned_staged_policy as stage
import rtm_parser_memory_holdout as holdout
import torch

RUN = 654
CONDITIONAL = "leaveBitLearned"
FROZEN = "inferredFrozenWeights"
BLEND = "queryWeightBlend"
LEARNED = inferred.ESTIMATOR
CONTROLS = ("inferredDirect", "sameHistoryDirect")
CANDIDATES = (CONDITIONAL, FROZEN, BLEND)
TAPES = {coverage.RUN: coverage.NAMESPACE, coverage.REPLICATION_RUN: coverage.REPLICATION_NAMESPACE,
         holdout.RUN: holdout.NAMESPACE}


def fit_queries(observations, families, inclusion, *, features=inferred.covariates, regularization=.07):
    library = torch.from_numpy(features())
    gate, known, seen = (np.asarray(column) for column in zip(*observations, strict=True))
    base = np.vstack((np.ones(16), inclusion[families]))
    with np.errstate(divide="ignore"):
        offsets = torch.from_numpy(np.log(base[gate]))
    match = torch.as_tensor((support.MASKS & known[:, None]) == seen[:, None])
    bits = 1 << np.arange(4)
    measured = torch.as_tensor((known[:, None] & bits) != 0)
    assert measured.any(dim=1).all()
    remaining = known[:, None] & ~bits
    partial = torch.as_tensor(((support.MASKS & remaining[..., None]) == (seen[:, None] & remaining)[..., None]))
    coefficients = torch.nn.Parameter(torch.zeros(library.shape[-1], dtype=torch.float64))
    training = library[gate]
    optimizer = torch.optim.LBFGS([coefficients], max_iter=100, line_search_fn="strong_wolfe",
                                  tolerance_grad=1e-10, tolerance_change=1e-13)

    def objective():
        optimizer.zero_grad()
        logits = training @ coefficients + offsets
        joint = logits.masked_fill(~match, -torch.inf).logsumexp(-1)
        context = logits[:, None, :].masked_fill(~partial, -torch.inf).logsumexp(-1)
        brier = ((1 - torch.exp(joint[:, None] - context)).square() * measured).sum(-1) / measured.sum(-1)
        loss = (logits.logsumexp(-1) - joint + brier).mean() + regularization * coefficients.square().sum() / 2
        loss.backward()
        return loss

    initial = float(objective().detach())
    optimizer.step(objective)
    final = float(objective().detach())
    assert final < initial and torch.isfinite(coefficients).all()
    return (library @ coefficients.detach()).softmax(-1).numpy(), {
        "initialLoss": initial, "fittedLoss": final, "signedRows": len(gate),
        "maskedTargets": int(measured.sum()), "coefficients": coefficients.detach().tolist()}


def models(history, source, *, extra_estimators=None):
    offered, prior, metadata = inferred.candidates(history, source, same_history_direct=True,
                                                   extra_estimators={CONDITIONAL: fit_queries, **(extra_estimators or {})})
    offered[BLEND] = {route: (offered[CONDITIONAL][route] + offered[FROZEN][route]) / 2 for route in (0, 1)}
    assert all(np.allclose(lanes[route].sum(-1), 1) for lanes in offered.values() for route in (0, 1))
    return offered, prior, metadata


def score_tape(tape, source, offered, prior):
    namespace = TAPES[tape["run"]]
    assert tape["namespace"] == namespace
    if tape["run"] == holdout.RUN:
        assert tape["forecastSeal"] == grouped.seal({"evidence": holdout.frozen_evidence(tape["rows"]),
                                                     "forecasts": tape["forecasts"]})
    verified = support.verified_calibration(tape, namespace, (holdout.PLANNER,))
    fitted = holdout.scoped_models(verified, source, offered, prior)
    for row in tape["rows"]:
        for event in (*row["initial"], row["effective"], row["preview"]):
            support.verified_parser(event, row["transport"], namespace)
    forecasts = holdout.numeric_forecasts(tape["rows"], fitted)
    truth, _ = support.confirm_outcomes(tape, namespace, {holdout.PLANNER: forecasts}, fitted)
    summary = support.summarize(tape["rows"], {holdout.PLANNER: forecasts}, truth, challenger=CONDITIONAL)[holdout.PLANNER]
    keep = (*CANDIDATES, *CONTROLS, LEARNED)
    return {"cases": len(truth), "calibrationSeal": tape["calibrationSeal"], "predictionsSeal": grouped.seal(forecasts),
            "brier": {name: summary["brier"][name] for name in keep},
            "panelBrier": {panel: {name: losses[name] for name in keep} for panel, losses in summary["panelBrier"].items()}}


def choose(reports):
    assert set(reports) == set(TAPES)
    diagnostics = {}
    for name in CANDIDATES:
        losses = [report["brier"] for report in reports.values()]
        average = mean(loss[name] for loss in losses)
        worst = max(loss[name] - min(loss[control] for control in (*CONTROLS, LEARNED)) for loss in losses)
        eligible = worst <= .008 and all(average < mean(loss[control] for loss in losses) for control in CONTROLS)
        diagnostics[name] = {"meanBrier": average, "worstRegret": worst, "eligible": eligible}
    selected = min((name for name in CANDIDATES if diagnostics[name]["eligible"]),
                   key=lambda name: diagnostics[name]["meanBrier"], default=None)
    return selected, diagnostics


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--history", type=Path, required=True)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--tape", type=Path, required=True, action="append")
    args = parser.parse_args()
    torch.set_num_threads(1)
    source = coverage.experiment.calibration_source(args.source)
    offered, prior, training = models(stage.load_archive(args.history), source)
    reports = {}
    for path in args.tape:
        tape = stage.load_archive(path)
        assert tape["run"] not in reports
        report = score_tape(tape, source, offered, prior)
        reports[tape["run"]] = report | {"archiveSha256": sha256(path.read_bytes()).hexdigest()}
    selected, diagnostics = choose(reports)
    print(json.dumps({"run": RUN, "selected": selected, "diagnostics": diagnostics, "training": training,
                      "historySha256": sha256(args.history.read_bytes()).hexdigest(),
                      "sourceSha256": sha256(args.source.read_bytes()).hexdigest(), "archives": reports}, indent=2, sort_keys=True))
