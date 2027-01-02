"""Experience pairs from the training set define a hidden-state change at the frozen final MLP."""

import torch


def embed(train, x):
    def unit(h):
        h = h.double()
        return h / h.norm(dim=1, keepdim=True).clamp_min(1e-20)

    a, b = unit(train), unit(x)
    mean = a.mean(0)
    scale = (a - mean).square().sum(1).mean().sqrt()
    if not torch.isfinite(scale) or scale <= 0:
        raise ValueError("Degenerate training features")
    return (a - mean) / scale, (b - mean) / scale


def weights(train, test):
    if len(train["h"]) % 2 or len(train["skip"]) != len(train["h"]):
        raise ValueError("Training displays must come in pairs")
    parts = [embed(train[k], test[k]) for k in ("h", "skip")]
    x, q = (torch.cat(blocks, dim=1) / 2**0.5 for blocks in zip(*parts, strict=True))
    gram = x @ x.T
    gram.diagonal().add_(0.125)
    return torch.cholesky_solve(x @ q.T, torch.linalg.cholesky(gram)).T


def episodes(train, w, rotate=0):
    def step(x):
        step = x.reshape(-1, 2, x.size(1)).flip(1).reshape_as(x).double() - x.double()
        return (w @ step.roll(rotate, 0)).to(x.dtype)

    return step(train["h"]), step(train["skip"])


def estimate(tail, train, test, w, mode=0):
    if mode not in range(4):
        raise ValueError("Unknown edit")
    h, s = episodes(train, w, 128 if mode == 3 else 0)
    return tail.replay(
        test["h"] + (h if mode != 2 else 0),
        test["skip"] + (s if mode != 1 else 0),
        test["aux"],
    )
