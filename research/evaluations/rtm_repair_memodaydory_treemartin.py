"""Preserve a learned continuous comparison after a synthetic tool call."""

import json
from random import Random

import rtm_repair_memodaydory_greenwing as e
import torch
import torch.nn.functional as F
from rtm_repair_memodaydory_reedfinch import r

SEEDS = range(42001001, 42001004)


def comparison(g, x, close=False):
    n = len(x)
    x[:, :2, 2] = r.rand(g, n, 2)
    cue = x[torch.arange(n), x[:, 7, :2].argmax(1), 2]
    cutoff = cue + 0.02 * (r.coins(g, n).to(r.D) * 2 - 1) if close else r.rand(g, n)
    x[:, 7, 2] = cutoff
    return x, torch.sign(cue - cutoff)


def pretrain(g, net, w):
    x, truth = comparison(g, e.stream(g, 2048)[0])
    params = [
        v
        for k, v in net.w.items()
        if k.startswith(tuple(f"model.layers.{j}." for j in range(3)))
    ] + [w]
    for v in params:
        v.requires_grad_(True)
    opt = torch.optim.Adam(params, lr=0.015)
    for _ in range(240):
        ids = torch.randint(len(x), (64,), generator=g)
        opt.zero_grad(set_to_none=True)
        scores = net.layer(e.hidden(net, x[ids]), 2)[:, -1] @ w
        loss = F.softplus(-scores * truth[ids]).mean()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(params, 1.0)
        opt.step()
    opt.zero_grad(set_to_none=True)
    for v in params:
        v.requires_grad_(False)


def sample(g, rng, tables, worlds, count, close=False):
    data = e.generate(g, rng, tables, worlds, count)
    data["x"], data["y"] = comparison(g, data["x"], close)
    return data


def experiment(seed):
    rng = Random(seed)
    g, _, net, head = r.init(seed)
    pretrain(g, net, head)
    tables = e.calibration(rng)
    w, h = e.fit(g, net, sample(g, rng, tables, e.TRAIN, 128))
    out = {}
    for close in (False, True):
        key = "close" if close else "ordinary"
        test = sample(g, rng, tables, range(8), 96, close)
        result = e.evaluate(net, head, test, w, h)
        if close:
            del result["qualified"]
        out[key] = result
    return dict(seed=seed, **out)


def study(seeds=SEEDS):
    torch.set_num_threads(1)
    return [experiment(seed) for seed in seeds]


if __name__ == "__main__":
    print(json.dumps(study(), sort_keys=True, allow_nan=False))
