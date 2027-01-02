"""AZIMUTH. Predict empirical utility contrasts from two past event pairs."""

import json

import rtm_repair_memodaydory_ketch as k
import torch
from rtm_repair_memodaydory_ketch import g, require, s
from rtm_repair_memodaydory_transit import gains

SEEDS = range(1620101, 1620105)
RESERVE = 1620105
KEYS = (*s.TRAIN, "linear")


def targets(log):
    """Each of the two events predicts the other, clustered by tool."""
    x, z = log.unbind(2)
    truth = x.flip(-1)
    raw = z.flip(-1)
    base = (truth == 0).double()

    def joint(y, w):
        a, b = (y == truth), (w == raw)
        return (a.double() + b.double()) / 4 + (a & b).double() / 2

    ref = joint(0, x ^ z)
    cols = []
    for y in (z, 1 - z):
        f = (y == truth).double() - base - 1 / 128
        j = joint(y, z) - ref
        cols.append(torch.stack([f, j], -1).mean((1, 2)))
    return torch.stack(cols, -1)


def read(net, mem, cal, theta, key):
    return s.predict(net, mem, cal, k.expand(theta[:86]), key)


def decode(out, theta):
    x = torch.cat(
        (out.second, out.route[:, None], torch.ones_like(out.route[:, None])), 1
    )
    return (x @ theta[76:].view(10, 4)).view(-1, 2, 2)


def contrasts(net, mem, cal, freq, theta, key):
    if key == "linear":
        return ((freq / freq.sum(1, keepdim=True)) @ theta.reshape(6, 4)).view(-1, 2, 2)
    return decode(read(net, mem, cal, theta, key), theta)


def scalar(net, mem, cal, freq, theta, key):
    t = (
        k.linear(freq, theta)
        if key == "linear"
        else k.predict(net, mem, cal, theta, key)
    )
    return gains(t)


def objective(y, labels, regret):
    error = (y - labels).square().mean()
    if not regret:
        return error
    zero = torch.zeros_like(y[:, :, :1])
    p = torch.cat((zero, y * 8), 2).softmax(-1)
    return error - (p[:, :, 1:] * labels).sum(-1).mean()


@torch.enable_grad()
def fit(inputs, labels, key, regret):
    theta = (
        0.12 * torch.arange(1, 117, dtype=g.DT).square().sin()
        if key != "linear"
        else torch.zeros(24, dtype=g.DT)
    )
    theta.requires_grad_()
    opt = torch.optim.Adam([theta], lr=0.025, foreach=False)
    for _ in range(96):
        opt.zero_grad(set_to_none=True)
        out = contrasts(*inputs, theta, key)
        loss = objective(out, 16 * labels, regret)
        loss.backward()
        opt.step()
    require(bool(theta.isfinite().all()), "Instability")
    return theta.detach().tolist()


def train(seed):
    net = g.network(seed)
    t, history = k.data(seed, True)
    freq = k.counts(history)
    x, cal = k.features(freq)
    mem = g.memory(net, x)
    future = k.log(t, 256, torch.Generator().manual_seed(seed * 100 + 12))
    labels = targets(future)
    counts = k.counts(future) / 256
    inputs = (net, mem, cal, freq)
    return {
        "scalar": {key: k.fit(*inputs, counts, key) for key in KEYS},
        **{
            task: {key: fit(inputs, labels, key, task == "regret") for key in KEYS}
            for task in ("regression", "regret")
        },
    }


if __name__ == "__main__":
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    print(
        json.dumps(
            {i: train(i) for i in (*SEEDS, RESERVE)}, sort_keys=True, allow_nan=False
        )
    )
