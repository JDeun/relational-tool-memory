"""Estimate a shared residual function per configuration on support data only."""

from collections import Counter

import torch
from rtm_qwen3_stream import finish, output


def margin(h, decoder):
    layer, proj, norm = decoder
    z = output(finish(h, layer), proj, norm)
    return z[:, 0] - z[:, 1]


def tangent(h, decoder):
    with torch.enable_grad():
        x = h.detach().requires_grad_(True)
        m = margin(x, decoder)
        g = torch.autograd.grad(m.sum(), x)[0]
    return m.detach(), g


def solve(k, y):
    kd = k.double()
    lam = kd.diag().mean() * 0.01
    assert lam > 0
    return torch.linalg.solve(kd + torch.eye(len(k), dtype=kd.dtype) * lam, y.double())


def vector(g, base, y):
    g = g.double()
    return (g.T @ solve(g @ g.T, 2 * y.double() - base.double()[:, None])).to(
        base.dtype
    )


def unit(x):
    return torch.nn.functional.normalize(x.double(), dim=1)


def grams(prompt):
    return Counter(
        prompt[i : i + n] for n in (2, 3, 4) for i in range(len(prompt) - n + 1)
    )


def chars(prompts, vocab):
    return unit(
        torch.tensor(
            [[row[t] for t in vocab] for row in map(grams, prompts)],
            dtype=torch.float64,
        )
    )


def train(x, texts, labels, decoder):
    base, g = tangent(x, decoder)
    v = vector(g, base, labels)
    vocab = sorted({word for prompt in texts for word in grams(prompt)})
    c = chars(texts, vocab)
    center = x.double().mean(0)
    z = unit(x - center)
    return {
        "v": v,
        "vocab": vocab,
        "c": c,
        "z": z,
        "center": center,
        "labels": labels,
        "cw": solve(c @ c.T, labels),
        "zw": solve(z @ z.T, labels),
    }


def read_one(h, prompt, fit, decoder):
    # Each call operates on one question and an immutable fitted relation.
    x = h[None]
    base, g = tangent(x, decoder)
    v = fit["v"]
    raw = margin(x + v.T, decoder)
    linear = base + g @ v
    mean = margin(x + v.mean(1), decoder)
    similarity = chars([prompt], fit["vocab"]) @ fit["c"].T
    z = unit(x - fit["center"])
    comparisons = {
        "base": base.repeat(4),
        "internal": raw,
        "linear": linear,
        "mean": mean.repeat(4),
        "inverse": raw.flip(0),
        "hidden": z @ fit["z"].T @ fit["zw"],
        "char": similarity @ fit["cw"],
        "nearest": fit["labels"][similarity.argmax().item()],
    }
    assert all(a.numel() == 4 and torch.isfinite(a).all() for a in comparisons.values())
    return {k: t.reshape(-1).tolist() for k, t in comparisons.items()}
