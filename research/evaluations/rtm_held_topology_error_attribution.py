"""Separate cross-tool correspondence error from the predictions inside each mode."""

import argparse
import gzip
import json
from functools import partial
from pathlib import Path
from statistics import mean

import numpy as np
import rtm_held_relation_topologies as trial
import rtm_six_field_acquisition as base
import torch

RUN = 582
VARIANTS = ("targetOnly", "uncapped", "protected", "exactModeBelief", "exactWithinMode", "exactBoth", "idealGate")


def conditional_distribution(reference, source, target, queries):
    exact = trial.posterior(reference, source, target, noise=0., mode_prior=np.full(4, .25))
    assert exact is not None
    partitions = exact.reshape(len(trial.study.MODES), -1)
    masses = partitions.sum(axis=1)
    predictions = (exact[:, None] * reference[2][:, queries]).reshape(len(masses), -1, len(queries)).sum(axis=1)
    np.divide(predictions, masses[:, None], out=predictions, where=masses[:, None] > 0)
    return masses, predictions


def decompose(row, reader, reference):
    source = base.evidence(row["source"])
    target = base.evidence([*row["targetInitial"], *(entry["execution"] for entry in row["plans"])])
    queries = row["queries"]
    beliefs, predictions = trial.transfer_components(reader, source, target, queries)
    np.testing.assert_allclose(beliefs, row["alignment"], atol=3e-6, rtol=0.)
    exact_masses, exact_predictions = conditional_distribution(reference, source, target, queries)
    ideal = exact_masses @ exact_predictions
    np.testing.assert_allclose(ideal, row["predictions"]["heldGrammarReference"], atol=2e-12, rtol=0.)
    supported = exact_masses > 0.
    masked = beliefs * supported
    masked = masked / masked.sum() if masked.sum() else exact_masses
    target_only = predictions[-1]
    mixture = beliefs @ predictions
    guarded = mixture if round(float(beliefs[-1]), 6) <= 1 / 3 else target_only
    np.testing.assert_allclose(guarded, row["predictions"]["trainedProtected"], atol=3e-6, rtol=0.)
    ideal_gate = min((target_only, mixture), key=lambda option: np.mean((option - ideal) ** 2))
    arms = np.stack((target_only, mixture, guarded, exact_masses @ predictions,
                     masked @ exact_predictions, ideal, ideal_gate))
    outcomes = np.array([outcome["rejected"] for outcome in row["outcomes"]])
    expected = np.mean((arms - ideal) ** 2, axis=1)
    measured = np.mean((arms - outcomes) ** 2, axis=1)
    return {"episode": row["episode"], "panel": row["panel"], "heldShape": trial.held_shape(row["episode"]),
            "idealRisk": float(np.mean(ideal * (1 - ideal))), "unmatchedModeMass": float(beliefs[~supported].sum()),
            "expectedExcess": dict(zip(VARIANTS, expected.tolist(), strict=True)),
            "measuredBrier": dict(zip(VARIANTS, measured.tolist(), strict=True))}


def summarize(rows, group):
    subset = [row for row in rows if group in ("all", row["panel"], row["heldShape"])]
    return {"policies": len(subset),
            **{key: mean(row[key] for row in subset) for key in ("idealRisk", "unmatchedModeMass")},
            **{key: {arm: mean(row[key][arm] for row in subset) for arm in VARIANTS}
               for key in ("expectedExcess", "measuredBrier")}}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("archive", type=Path)
    parser.add_argument("--weights", type=Path, required=True)
    args = parser.parse_args()
    torch.set_num_threads(2)
    with gzip.open(args.archive, "rt", encoding="utf-8") as handle:
        original = json.load(handle)
    model, training = trial.load_candidate(args.weights)
    assert original["run"] == trial.RUN and original["reader"] == training["sha256"]
    reference = trial.comparison_bank(trial.HELD_SHAPES, include_original=False)
    rows = [decompose(row, partial(base.neural_predict, model), reference) for row in original["rows"]]
    summary = {group: summarize(rows, group) for group in ("all", *trial.study.MODES, *trial.HELD_SHAPES)}
    print(json.dumps({"run": RUN, "archiveRelease": original["release"], "reader": original["reader"],
                      "archiveForecastSeal": original["forecastSeal"], "summary": summary}, sort_keys=True, indent=2))


if __name__ == "__main__":
    main()
