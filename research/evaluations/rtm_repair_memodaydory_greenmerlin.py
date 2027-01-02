"""Pair log potentials computed directly from moments, followed by shrinkage."""

import json

import numpy as np
import rtm_repair_memodaydory_cinnamondove as d
import torch

fit = f = d.fit
b, t = f.b, f.t
SEEDS = range(100901001, 100901005)
ARMS = d.ARMS + ("full", "default", "independent")


def coefficients(mean, cross):
    other = np.roll(mean, -1, axis=1)
    a = np.log(1 + mean + other + cross)
    b = np.log(1 + mean - other - cross)
    c = np.log(1 - mean + other - cross)
    d = np.log(1 - mean - other + cross)
    left = (a + b - c - d) / 4
    right = (a - b + c - d) / 4
    singles = left + np.roll(right, 1, axis=1) - np.arctanh(mean)
    return np.stack((singles, (a - b - c + d) / 4), axis=-1)


def features(weights, rho):
    avg = weights @ f.f.R
    return coefficients(rho * avg, rho**2 * (weights @ f.RING)), 1 - abs(avg).mean(
        -1, keepdims=True
    )


def shrink(params):
    out = {}
    for k in ("tab", "adapter"):
        out[k] = 1 + 0.25 * (params[k] - 1)
    for k in ("memory", "simple"):
        u, v, w = params[k]
        out[k] = [1 + 0.25 * (u - 1), 1 + 0.25 * (v - 1), 0.25 * w]
    out["full"] = params["memory"]
    return out


def calibrate(system, rng):
    data = f.work(
        system, rng, [rng.choice(6, size=2, replace=False) for _ in range(12)]
    )
    x = data["feat"]
    mean = np.tanh(x[:, :, 0])
    data["feat"] = coefficients(mean, x[:, :, 1] + f.ring(mean))
    return shrink(f.grid(data))


def channel(system, tokens, weights, name, params, pre):
    _, obs, _, x, cue, args, plain = tokens
    base, head, _, _, rho, k, _ = system
    bits = cue.numpy()
    if name in ("raw", "table", "calibrated"):
        tab = t.tables(k, weights, bits.astype(int) if name == "table" else obs)
        return (fit.scaled(tab, params["tab"]) if name == "calibrated" else tab), 0.0
    if name in ("adapter", "tree"):
        tab = t.tree(weights @ k[15].T, bits)
        return (fit.scaled(tab, params["adapter"]) if name == "tree" else tab), 0.0
    if name == "remove":
        return np.full((len(x), 16), 1 / 16), 0.0
    if name == "sign":
        return b.probs(bits * rho * (weights @ b.f.R)), 0.0
    feat, u = features(weights[:, ::-1] if name == "reverse" else weights, rho)
    if name == "simple":
        return fit.analytic(feat, u, bits, params["simple"]), 0.0
    alpha, gamma, lam = params["memory"]
    if name == "default":
        alpha, gamma, lam = 1.0, 1.0, 0.0
    if name == "full":
        alpha, gamma, lam = params["full"]
    if name == "independent":
        feat, _ = f.features(weights, rho)
    if name in ("single", "independent"):
        gamma = 0.0
    if name == "no_feedback":
        lam = 0.0
    val = fit.write(feat, (alpha, gamma))
    if name == "transplant":
        val = np.roll(val, 1, axis=1)
    s, n, reads = pre
    direct = name == "external"
    T, ref = (s, b.vec(val)) if direct else fit.memory.inject(s, n, b.vec(val))
    last, y, _, _ = fit.memory.tail(args, T, n, ref, lam, direct)
    logits = t.a.replay(base, x, torch.stack([*reads, last], 1)) @ head
    error = float(abs(logits - plain @ head).max())
    assert error < 1.0e-10 and torch.equal(logits.sign(), (plain @ head).sign())
    return fit.read(y.numpy(), bits), error


def block(*args):
    return d.block(*args, reader=channel)


def study(seeds=SEEDS):
    torch.set_num_threads(1)
    return d.report(
        [d.trial(seed, calibrate, ARMS, "memory", block) for seed in seeds], seeds, ARMS
    )


if __name__ == "__main__":
    print(json.dumps(study(), sort_keys=True, allow_nan=False))
