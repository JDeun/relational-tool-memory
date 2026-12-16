"""Test constrained residuals on matching direct and model features."""

import argparse
from pathlib import Path

import torch
from rtm_internal_readout import DEVELOPMENT, MODELS, SHARED, inputs, print_report, sha256_file

REGULARIZATION = (.1, 1., 10.)
LIMIT = .25


def fit(vector, anchor, observed, strength):
    vector, anchor, observed = vector.double(), anchor.double(), observed.double()
    center = vector.mean(0)
    scale = vector.std(0, unbiased=False).clamp_min(1e-4)
    standardized = ((vector - center) / scale).clamp(-8, 8)
    design = torch.cat((torch.ones_like(anchor[:, None]), standardized), -1)
    probability = anchor.sigmoid()
    slope = probability * (1 - probability)
    linearized = design * slope[:, None]
    gram = linearized.T @ linearized / len(vector)
    rhs = linearized.T @ (observed - probability) / len(vector)
    coeff = torch.linalg.solve(gram + strength * torch.eye(design.shape[1], dtype=gram.dtype), rhs)
    return center, scale, coeff


def predict(vector, anchor, model):
    center, scale, coeff = model
    standardized = ((vector.double() - center) / scale).clamp(-8, 8)
    correction = (coeff[0] + standardized @ coeff[1:]).clamp(-LIMIT, LIMIT)
    return (anchor.double() + correction).sigmoid()


def screen(args):
    cases, anchor, sets, observed, slices = inputs(args.data, args.features)
    direct = sets["linear"]
    features = {"direct": direct}
    for model in MODELS:
        with_memory, without = (sets[f"{model}/{mode}"][:, SHARED:] for mode in ("memory", "off"))
        features[model] = torch.cat((direct, with_memory - without), -1)
    groups = {run: torch.tensor(slices == run) for run in DEVELOPMENT}
    exact = torch.tensor([sum(case["masses"][1::2]) for case in cases], dtype=torch.float64)
    scores = {}
    for arm, vector in features.items():
        scores[arm] = {}
        for strength in REGULARIZATION:
            losses, improvements = [], []
            for held in groups.values():
                readout = fit(vector[~held], anchor[~held], observed[~held], strength)
                forecast = predict(vector[held], anchor[held], readout)
                current = (forecast - observed[held]).square()
                losses.append(current)
                improvements.append((exact[held] - observed[held]).square() - current)
            scores[arm][str(strength)] = {"brier": float(torch.cat(losses).mean()),
                                            "gainOverExact": float(torch.cat(improvements).mean()),
                                            "perCohort": {str(run): float(gain.mean())
                                                          for run, gain in zip(DEVELOPMENT, improvements, strict=True)}}
    print_report({"run": 680, "cases": len(cases), "scores": scores,
                  "exactBrier": float((exact - observed).square().mean()),
                  "datasetSha256": sha256_file(args.data),
                  "featureSha256": {path.name: sha256_file(path) for path in args.features}})


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--features", type=Path, nargs=len(MODELS), required=True)
    torch.set_num_threads(4)
    screen(parser.parse_args())
