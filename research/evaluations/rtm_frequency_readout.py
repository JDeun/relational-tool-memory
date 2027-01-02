"""R759. Fit the conditional response forecasts under their estimated observation frequency."""

from pathlib import Path

import numpy as np
import rtm_delayed_confirmation as delayed
import torch

b = delayed.b
ROOT = Path("research/results")


def frequency(raw):
    noisy = raw.new_tensor([0.99 if i & 2 else 0.01 for i in range(16)])
    yes = raw @ noisy
    probabilities = torch.stack([1 - yes, yes], 1)
    assert probabilities.min() > 0.009999 and probabilities.max() < 0.990001
    return probabilities


def fit(x, y, w):
    w = w / w.sum()
    center = w @ x
    bias = w @ y
    scale = (w @ (x - center).square()).sqrt().clamp_min(1e-8)
    features = (x - center) / scale
    gram = features.T @ (w[:, None] * features)
    rhs = features.T @ (w * (y - bias))
    coeff = torch.linalg.solve(gram + 0.01 * torch.eye(x.shape[1], dtype=x.dtype), rhs)
    return center, scale, coeff, bias


def predict(features, context, conditional, weights, split):
    train = torch.arange(len(features)) < split
    output = features.new_full((len(features), 2), torch.nan)
    for k in range(4):
        a, b = (context[:split] == k), ~train & (context == k)
        for i in range(2):
            center, scale, coeff, bias = fit(features[:split][a], conditional[a, i], weights[a, i])
            output[b, i] = (bias + ((features[b] - center) / scale) @ coeff).clamp(0, 1)
    assert torch.isfinite(output[~train]).all()
    return output[~train]


def study():
    samples = delayed.examples()
    names = delayed.probe.MODELS
    files = [ROOT / f"rtm-autoresearch-751-{n}.json.gz" for n in names]
    reference, _ = delayed.forecasts(samples, files)
    raw = torch.tensor([s["row"][1] for s in samples], dtype=torch.float64)
    ctx = torch.tensor([s["row"][0] for s in samples])
    conditional = torch.tensor([s["targets"] for s in samples[:256]], dtype=torch.float64)
    weights = frequency(raw[:256])
    take = torch.arange(256), torch.tensor([s["reply"] for s in samples[256:]])
    inputs = {"raw": raw}
    for file in files:
        proof = b.fresh.read(file)
        anchor = torch.tensor(proof["anchors"], dtype=torch.float64)[ctx, 16:]
        inputs[proof["model"] + "/aligned"] = torch.tensor(proof["aligned"], dtype=torch.float64) - anchor
    results = {}
    for name, x in inputs.items():
        # Only train-side tensors include the conditional forecasts or the weights.
        old = predict(x, ctx, conditional, torch.ones_like(weights), 256)[take]
        torch.testing.assert_close(old, reference[name], rtol=0, atol=1e-10)
        new = predict(x, ctx, conditional, weights, 256)[take]
        results[name] = (old, new)
    labels = delayed.labels(samples[256:])
    direct = reference["direct"].numpy()
    table = {}
    for name, (old, new) in results.items():
        previous, current = old.numpy(), new.numpy()
        losses = [float(np.mean((y - labels) ** 2)) for y in (previous, current)]
        mse = [float(np.mean((y - direct) ** 2)) for y in (previous, current)]
        table[name] = {
            "brier": losses,
            "mse": mse,
            "gain": losses[0] - losses[1],
            "pass": losses[1] <= losses[0] + 0.0005 and mse[1] <= 0.9 * mse[0],
        }
    return {
        "run": 759,
        "trainingCases": 256,
        "testCases": 256,
        "order": ["uniform", "weighted"],
        "direct": float(np.mean((direct - labels) ** 2)),
        "results": table,
        "advance": sum(table[n + "/aligned"]["pass"] for n in names) >= 2,
    }


if __name__ == "__main__":
    torch.set_num_threads(1)
    b.decoder.print_report(study())
