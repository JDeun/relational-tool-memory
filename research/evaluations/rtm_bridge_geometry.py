"""Does the learned adapter mostly encode a marginal rather than the joint?"""

import argparse
from pathlib import Path

import rtm_fresh_backbone_trial as fresh
import torch
from rtm_internal_readout import print_report, sha256_file
from safetensors.torch import load_file


def geometry(matrix):
    assert matrix.ndim == 2 and matrix.shape[1] == 16
    centered = matrix - matrix.mean(1, keepdim=True)
    components = centered.reshape(len(centered), 8, 2)
    signal = components.mean(1, keepdim=True).expand_as(components).reshape_as(matrix)
    residual = centered - signal
    total = float(centered.square().sum())
    assert total > 0
    singular = torch.linalg.svdvals(centered)
    assert abs(float((signal * residual).sum())) <= 1e-12 * total
    return {
        "targetFraction": float(signal.square().sum()) / total,
        "remainingFraction": float(residual.square().sum()) / total,
        "firstComponentFraction": float(singular[0] ** 2) / total,
        "centeredNorm": total**0.5,
        "detailNorm": float(residual.norm()),
        "singularValues": singular.tolist(),
    }


def inspect(path, expected):
    assert sha256_file(path) == expected
    params = load_file(path)
    matrix = params["projection"].double()
    gate = params["gate.weight"].double()
    assert matrix.shape[1] == 64 and gate.shape == (1, len(matrix) + 64)
    columns = matrix[:, 16:32]
    weights = gate[:, len(matrix) + 16 : len(matrix) + 32]
    same = max(float(torch.pdist(columns[:, k::2].T).max()) for k in (0, 1))
    span = max(float(torch.pdist(weights[:, k::2].T).max()) for k in (0, 1))
    return {
        "sha256": expected,
        "width": len(matrix),
        "projection": geometry(columns),
        "gate": geometry(weights),
        "maxSameResultDistance": same,
        "gateChangeBound": min(1.0, span / 4),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--r672", type=Path, required=True)
    parser.add_argument("--r675", type=Path, required=True)
    args = parser.parse_args()
    torch.set_num_threads(1)
    models = {}
    for cohort in (674, 677):
        for model, (run, expected) in fresh.BRIDGES[cohort].items():
            models[model] = inspect(getattr(args, f"r{run}") / f"{model}.safetensors", expected)
    count = sum(row["projection"]["targetFraction"] >= 0.99 for row in models.values())
    assert len(models) == 7
    print_report({"run": 743, "models": models, "over99": count, "marginalDominates": count >= 6})


if __name__ == "__main__":
    main()
