"""Isolate information lost between a relation distribution and frozen hidden states."""

import argparse
from pathlib import Path

import torch
from rtm_internal_readout import (
    DEVELOPMENT,
    MODELS,
    SHARED,
    inputs,
    print_report,
    sha256_file,
)

STRENGTH = (0.0001, 0.01, 1.0)
FORMS = ("pooled", "context", "quadratic")


def vectors(raw, form):
    if form != "quadratic":
        return raw
    i, j = torch.triu_indices(raw.shape[1], raw.shape[1])
    return torch.cat((raw, raw[:, i] * raw[:, j]), -1)


def fit(raw, target, form, strength):
    features = vectors(raw, form)
    center = features.mean(0)
    scale = features.std(0, unbiased=False).clamp_min(1e-8)
    x = (features - center) / scale
    intercept = target.mean()
    gram = x.T @ x / len(x)
    rhs = x.T @ (target - intercept) / len(x)
    coeff = torch.linalg.solve(gram + strength * torch.eye(x.shape[1], dtype=x.dtype), rhs)
    return center, scale, coeff, intercept


def predict(raw, form, model):
    center, scale, coeff, intercept = model
    return (intercept + ((vectors(raw, form) - center) / scale) @ coeff).clamp(0, 1)


def screen(data, features):
    cases, _, sets, observed, slices = inputs(data, features)
    exact = torch.tensor([sum(c["masses"][1::2]) for c in cases], dtype=torch.float64)
    ctx = torch.tensor([c["ctx"] for c in cases])
    cohorts = {str(run): torch.tensor(slices == run) for run in DEVELOPMENT}
    table = {}
    for name in MODELS:
        raw = sets[f"{name}/memory"][:, SHARED:].double() - sets[f"{name}/off"][:, SHARED:].double()
        assert raw.shape == (3072, 16)
        for form in FORMS:
            groups = [ctx >= 0] if form == "pooled" else [ctx == k for k in range(4)]
            for strength in STRENGTH:
                forecast = torch.full_like(exact, torch.nan)
                for held in cohorts.values():
                    for group in groups:
                        train, test = ~held & group, held & group
                        model = fit(raw[train], exact[train], form, strength)
                        forecast[test] = predict(raw[test], form, model)
                assert torch.isfinite(forecast).all()
                error = (forecast - exact).square()
                table[f"{name}/{form}/{strength}"] = {
                    "mse": float(error.mean()),
                    "perCohort": {k: float(error[v].mean()) for k, v in cohorts.items()},
                    "brier": float((forecast - observed).square().mean()),
                }
    best = min(table, key=lambda k: (table[k]["mse"], k))
    return {
        "run": 698,
        "cases": len(cases),
        "table": table,
        "selected": best,
        "approximationPass": max(table[best]["perCohort"].values()) <= 0.0005,
        "exactBrier": float((exact - observed).square().mean()),
        "dataset": sha256_file(data),
        "states": {p.name: sha256_file(p) for p in features},
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--features", nargs=2, type=Path, required=True)
    args = parser.parse_args()
    torch.set_num_threads(4)
    print_report(screen(args.data, args.features))
