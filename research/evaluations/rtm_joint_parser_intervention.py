"""A matched-marginal control on signed R617 parser interventions."""

import argparse
import json
from pathlib import Path

import numpy as np
import rtm_approval_coverage as coverage
import rtm_effective_route_memory as routes
import rtm_grouped_memory_training as grouped
import rtm_inferred_parser_support as inferred
import rtm_learned_approval_support as support
import rtm_learned_staged_policy as stage
import torch

RUN = 619


def evaluate(archive, history, source):
    assert archive["run"] == coverage.REPLICATION_RUN
    models = coverage.experiment.calibration_source(source)
    selected, prior, _ = inferred.candidates(stage.load_archive(history), models)
    fitted = inferred.fit_targets(archive, models, selected, prior)
    forecast = inferred.predict(archive, fitted)
    joint_forecasts, marginal_forecasts, changed, covariances = [], [], [], []
    for row, readout in zip(archive["rows"], forecast[coverage.FIXED], strict=True):
        current, preview = (row[key] for key in ("effective", "preview"))
        scope, route = current["request"]["scope_id"], current["values"]["dispatch"]
        before, _ = routes.states(row["initial"], (), include_pool=False)
        gate, known, seen = before[route]
        masses = fitted[coverage.FIXED][scope][route][inferred.ESTIMATOR][gate]
        conditional = support.normalize(masses * ((support.MASKS & known) == seen))
        target = (support.MASKS & (1 << row["query"])) != 0
        position = 1 << preview["request"]["profile"]
        result = position * preview["values"]["parser"]
        witness = (support.MASKS & position) == result
        baseline = float(conditional[target].sum())
        witnessed = float(conditional[witness].sum())
        both = float(conditional[target & witness].sum())
        assert witnessed > 0
        adapted = both / witnessed
        assert abs(adapted - readout[inferred.ESTIMATOR]) < 1e-12
        independent = (witnessed * baseline) / witnessed
        assert abs(independent - baseline) < 1e-14
        marginal_forecasts.append(independent)
        joint_forecasts.append(adapted)
        changed.append(abs(adapted - baseline) >= .005)
        covariances.append(both - witnessed * baseline)
    arrays = {"joint": joint_forecasts, "matchedMarginal": marginal_forecasts}
    seal = grouped.seal(arrays)
    truth, corrections = support.confirm_outcomes(archive, archive["namespace"], forecast, fitted)
    assert corrections == 64 and seal == grouped.seal(arrays)
    joint, marginal = (np.square(np.asarray(probs) - truth) for probs in arrays.values())
    delta = marginal - joint
    draws = support.block_draws(archive["rows"])
    novel = np.asarray([row["panel"].startswith("novel/") for row in archive["rows"]])
    variants = {"all": np.full(len(truth), True), "novel": novel, "familiar": ~novel}
    report = {name: {"cases": int(mask.sum()), "jointBrier": float(joint[mask].mean()),
                     "marginalBrier": float(marginal[mask].mean()), "gain": float(delta[mask].mean()),
                     "changedAfterIntervention": int(np.count_nonzero(np.asarray(changed) & mask)),
                     "meanAbsoluteCovariance": float(np.abs(np.array(covariances)[mask]).mean())}
              for name, mask in variants.items()}
    report["all"]["gain95Interval"] = np.quantile(delta[draws].mean(axis=-1), [.025, .975]).tolist()
    return {"run": RUN, "forecastSeal": seal, "physicalSeal": archive["forecastSeal"], "corrections": corrections,
            "report": report, "forecasts": arrays,
            "identicalBeforeWitness": len(truth), "minimumEffectShown": .005}


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--archive", type=Path, required=True)
    parser.add_argument("--history", type=Path, required=True)
    parser.add_argument("--source", type=Path, required=True)
    args = parser.parse_args()
    torch.set_num_threads(1)
    print(json.dumps(evaluate(stage.load_archive(args.archive), args.history, args.source), sort_keys=True, indent=2))
