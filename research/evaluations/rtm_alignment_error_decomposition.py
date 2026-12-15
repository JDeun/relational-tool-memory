"""Locate field-transfer error without changing any held forecast."""

import argparse
import gzip
import json
from pathlib import Path
from statistics import mean

import numpy as np
import torch

from rtm_connected_acquisition import load
import rtm_cross_tool_field_alignment as study
import rtm_six_field_acquisition as base

RUN = 579
UNIFORM = np.full(len(study.MODES), 1 / len(study.MODES))


def analyze(model, empirical, actual_prior, row):
    source = base.evidence(row["source"])
    target = base.evidence([*row["targetInitial"], *(plan["execution"] for plan in row["plans"])])
    queries = row["queries"]
    direct = study.weights(empirical, source, target)
    exact_modes = direct.reshape(len(study.MODES), -1).sum(-1)
    valid = exact_modes > 0
    learned_modes = np.array(row["alignment"])
    discarded = float(learned_modes[~valid].sum())
    masked = learned_modes * valid
    masked /= masked.sum()
    direct_joint = direct.reshape(len(study.MODES), -1)
    table = study.RULES[:, queries].reshape(len(study.MODES), -1, len(queries))
    numerator = np.einsum("md,mdq->mq", direct_joint, table)
    exact_rows = np.divide(numerator, exact_modes[:, None], where=valid[:, None], out=np.zeros_like(numerator))
    source_values = study.source_reader(model, source)
    destination = base.neural_predict(model, target, queries)
    learned_rows = np.vstack((source_values[study.TABLES][:, queries], destination))
    ideal = study.weights(actual_prior, source, target, mode_prior=UNIFORM) @ study.RULES[:, queries]
    forecasts = {
        "observedLearned": learned_modes @ learned_rows,
        "maskedLearned": masked @ learned_rows,
        "exactModeWeights": exact_modes @ learned_rows,
        "exactConditional": masked @ exact_rows,
        "exactBoth": exact_modes @ exact_rows,
    }
    assert np.max(np.abs(forecasts["observedLearned"] - row["predictions"]["adaptiveTransfer"])) <= 2e-6
    assert np.max(np.abs(forecasts["exactBoth"] - row["predictions"]["direct"])) <= 1e-12
    outcomes = np.array([item["rejected"] for item in row["outcomes"]])
    return {"episode": row["episode"], "panel": row["panel"], "unsupportedModeMass": discarded,
            "unsupportedModes": int((~valid).sum()), "idealRisk": float(np.mean(ideal * (1 - ideal))),
            "expectedExcess": {name: float(np.mean((predicted - ideal) ** 2)) for name, predicted in forecasts.items()},
            "observedBrier": {name: float(np.mean((predicted - outcomes) ** 2)) for name, predicted in forecasts.items()}}


def summary(rows):
    output = {}
    for panel in ("all", *study.MODES):
        cohort = [row for row in rows if panel in ("all", row["panel"])]
        statistics = {key: {arm: mean(row[key][arm] for row in cohort) for arm in cohort[0][key]}
                      for key in ("expectedExcess", "observedBrier")}
        output[panel] = {"policies": len(cohort), "idealRisk": mean(row["idealRisk"] for row in cohort),
                         "unsupportedModeMass": mean(row["unsupportedModeMass"] for row in cohort),
                         "policiesWithExcludedMode": sum(row["unsupportedModes"] > 0 for row in cohort),
                         **statistics}
    return output


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("archive", type=Path)
    parser.add_argument("--weights", type=Path, required=True)
    args = parser.parse_args()
    torch.set_num_threads(2)
    with gzip.open(args.archive, "rt", encoding="utf-8") as handle:
        archived = json.load(handle)
    models, metadata = load(args.weights)
    assert metadata["models"]["connected"]["sha256"] == archived["reader"]
    empirical = base.distribution([count + .5 for count in metadata["familyCounts"]])
    actual_prior = base.distribution(base.WEIGHTS[0])
    rows = [analyze(models["connected"], empirical, actual_prior, row) for row in archived["rows"]]
    print(json.dumps({"run": RUN, "release": archived["release"], "summary": summary(rows), "rows": rows},
                     indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
