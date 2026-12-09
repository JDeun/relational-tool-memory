import json
import sys
from statistics import mean

import torch
from torch.nn import functional as F


RIDGE = 0.01
MAX_STEPS = 12
MAX_HALVINGS = 8


def brier(p, target):
    return 2 * ((p - target) ** 2 + target * (1 - target))


def vote(row, mask):
    a, b = row["features"]
    first, second = row["history"]
    parity = (a & (mask & 1)) ^ (b & (mask >> 1))
    return (first + (second ^ (mask >> 1)) - 1) * (1 - 2 * parity)


def design(rows, name, mask):
    features = []
    for row in rows:
        memory = row["memory"]
        assert len(memory) == 64
        extras = {"query": [], "E": memory[:32], "ER": memory, "normalized": [vote(row, mask)]}
        features.append(row["features"] + extras[name])
    return torch.tensor(features, dtype=torch.float64)


def fit(training, target, evaluation):
    center, scale = training.mean(dim=0), training.std(dim=0, correction=0).clamp_min(1e-6)

    def standardize(features):
        return torch.cat(((features - center) / scale, torch.ones((len(features), 1), dtype=torch.float64)), dim=1)

    x, test = standardize(training), standardize(evaluation)
    ridge = RIDGE * torch.eye(x.shape[1], dtype=torch.float64)
    weight = torch.zeros(x.shape[1], dtype=torch.float64)

    def loss(params):
        return F.binary_cross_entropy_with_logits(x @ params, target) + RIDGE * params.square().sum() / 2

    iterations = 0
    for _ in range(MAX_STEPS):
        prob = (x @ weight).sigmoid()
        gradient = x.T @ (prob - target) / len(target) + RIDGE * weight
        if gradient.abs().max().item() <= 1e-8:
            break
        curvature = prob * (1 - prob)
        hessian = x.T @ (curvature[:, None] * x) / len(target) + ridge
        delta = torch.linalg.solve(hessian, gradient)
        old = loss(weight)
        for halving in range(MAX_HALVINGS + 1):
            candidate = weight - delta * (0.5 ** halving)
            if loss(candidate) <= old:
                weight = candidate
                iterations += 1
                break
        else:
            break

    training_prob = (x @ weight).sigmoid()
    gradient = x.T @ (training_prob - target) / len(target) + RIDGE * weight
    assert torch.isfinite(weight).all()
    return (test @ weight).sigmoid().tolist(), {
        "iterations": iterations, "max_abs_gradient": gradient.abs().max().item(),
        "training_brier": (2 * (training_prob - target).square()).mean().item(),
    }


def main():
    torch.set_num_threads(1)
    runs = []
    for path in sys.argv[1:]:
        with open(path) as source:
            report = json.load(source)
        train, holdout = report["bridge"]["training"], report["bridge"]["holdout"]
        mask = report["fittedCounts"]["normalizedPairLookup"]["selectedMask"]
        test = [item for group in holdout for item in (group["clean"], *group["corrupted"])]
        target = torch.tensor([row["target"] for row in train], dtype=torch.float64)
        assert len(train) == 48 and len(test) == 12 and sum(group["mass"] for group in holdout) == 1

        def score(predictions, index):
            return sum(group["mass"] * brier(predictions[3 * i + index], group["target"])
                       for i, group in enumerate(holdout))

        metrics = {}
        for name in ("query", "E", "ER", "normalized"):
            p, trace = fit(design(train, name, mask), target, design(test, name, mask))
            clean = score(p, 0)
            dirty = [score(p, i) for i in (1, 2)]
            metrics[name] = {**trace, "corrected_brier": clean, "corrupted_brier": dirty,
                             "correction_gain": mean(dirty) - clean, "predictions": p}
        frequency = score([row["frequency"] for row in test], 0)
        normalized = metrics["normalized"]
        runs.append({"seed": report["runs"][0]["seed"], "training_digest": report["trainingDigest"], "mask": mask,
                     "direct_frequency_brier": frequency, "metrics": metrics,
                     "R_increment": metrics["E"]["corrected_brier"] - metrics["ER"]["corrected_brier"],
                     "normalized_control_passes": normalized["corrected_brier"] - frequency < 0.02
                     and normalized["correction_gain"] >= 0.03})

    assert [case["seed"] for case in runs] == [11, 23, 47]
    print(json.dumps({"run": "046", "ridge": RIDGE, "max_newton_steps": MAX_STEPS,
                      "max_halvings": MAX_HALVINGS, "runs": runs}, indent=2))


if __name__ == "__main__":
    main()
