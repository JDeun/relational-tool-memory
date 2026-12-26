"""YAWL. Canonicalize a verified history once under polarity reversal."""

import json

import rtm_repair_memodaydory_ketch as k
import torch
from rtm_repair_memodaydory_ketch import g, require, s

SEEDS = range(1610401, 1610405)
MODES = (*s.TRAIN, "linear")


def mirror(freq):
    return freq.view(-1, 2, 3).flip(-1).flatten(1)


def canonical(freq):
    other = mirror(freq)
    diff = other - freq
    sign = torch.where(diff[:, 0] != 0, diff[:, 0], diff[:, 3]).sign()
    return torch.where(sign[:, None] < 0, other, freq), sign


def estimate(net, freq, mem, cal, theta, mode):
    return (
        k.linear(freq, theta)
        if mode == "linear"
        else k.predict(net, mem, cal, theta, mode)
    )


def fit(net, freq, mem, cal, direction, labels, mode):
    theta = (
        (0.12 * torch.arange(1, 87, dtype=g.DT).square().sin())
        if mode != "linear"
        else torch.zeros(6, dtype=g.DT)
    )
    theta.requires_grad_()
    opt = torch.optim.Adam([theta], lr=0.025, foreach=False)
    for _ in range(96):
        opt.zero_grad(set_to_none=True)
        t = direction * estimate(net, freq, mem, cal, theta, mode)
        loss = -(labels * k.laws(t).log()).sum(-1).mean()
        loss.backward()
        opt.step()
    require(bool(theta.isfinite().all()), "Instability")
    return theta.detach().tolist()


def train(seed):
    net = g.network(seed)
    t, history = k.data(seed, True)
    freq = k.counts(history)
    core, direction = canonical(freq)
    x, cal = k.features(core)
    mem = g.memory(net, x)
    labels = (
        k.counts(k.log(t, 256, torch.Generator().manual_seed(seed * 100 + 12))) / 256
    )
    return {
        "plain": k.train(seed),
        "canonical": {m: fit(net, core, mem, cal, direction, labels, m) for m in MODES},
    }


if __name__ == "__main__":
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    print(
        json.dumps(
            {seed: train(seed) for seed in SEEDS}, sort_keys=True, allow_nan=False
        )
    )
