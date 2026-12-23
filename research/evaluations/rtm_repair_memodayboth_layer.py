"""Decompose a two-view policy into a common part and an odd part before editing."""

import math

import rtm_repair_memodayscope_layer as scope
import torch
from rtm_repair_memodaygain_clock import _unit


def states(a):
    return torch.stack((a["h"].double(), a["final"].double()))


def inputs(left, right):
    return (left + right) * 0.5, left - right, left


def features(pair, center):
    return torch.cat(
        [_unit(row) for row in pair - center[:, None, :]], dim=1
    ) / math.sqrt(2)


def fit(left, labels):
    if (
        left.ndim != 3
        or left.shape[:2] != (2, 256)
        or labels.shape != (256,)
        or not (labels.abs() == 1).all()
    ):
        raise ValueError("Expected the 256 training decisions in paired order")
    other = torch.arange(256, device=left.device) ^ 1
    y = labels.double()
    targets = inputs(y, y[other])
    targets = (targets[0], targets[1] * 0.5, targets[2])
    weights, offsets, centers = [], [], []
    eye = torch.eye(len(y), device=left.device, dtype=torch.float64)
    for site, (x, t) in enumerate(
        zip(inputs(left, left[:, other]), targets, strict=True)
    ):
        center = x.mean(1) if site != 1 else torch.zeros_like(x[:, 0])
        z = features(x, center)
        mean = z.mean(0) if site != 1 else torch.zeros_like(z[0])
        bias = t.mean() if site != 1 else t.new_zeros(())
        h = z - mean
        gram = h @ h.T
        w = torch.stack(
            [
                h.T @ torch.linalg.solve(gram + penalty * eye, t - bias)
                for penalty in (1.0, 0.01)
            ],
            dim=1,
        )
        weights.append(w)
        offsets.append(bias - mean @ w)
        centers.append(center)
    return {
        "centers": torch.stack(centers),
        "weights": torch.stack(weights),
        "offsets": torch.stack(offsets),
    }


def project(w, x, i):
    return features(x, w["centers"][i]) @ w["weights"][i] + w["offsets"][i]


def scores(w, a, b):
    u, v, _ = inputs(states(a), states(b))
    return project(w, u, 0), project(w, v, 1)


def intervene(tail, a, b, direction, z):
    if z.ndim != 1 or len(z) != len(a["h"]) or direction.shape != (a["h"].shape[1],):
        raise ValueError("Need a single scalar per policy and one edit direction")
    step = (3 * z).tanh().float()[:, None] * direction
    x, da = scope.source_logits(tail, a, step)
    y, db = scope.source_logits(tail, b, -step)
    return scope.contrast(x, y), torch.stack([x, y]), torch.stack([da, db])
