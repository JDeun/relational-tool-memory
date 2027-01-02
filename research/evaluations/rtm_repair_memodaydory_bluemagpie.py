"""Train tied and untied filters on identical synthetic comparisons."""

import json
from random import Random

import rtm_repair_memodaydory_greenwing as e
import rtm_repair_memodaydory_nuthatchbird as n
import torch
import torch.nn.functional as F
from rtm_repair_memodaydory_reedfinch import r
from rtm_repair_memodaydory_treemartin import comparison, sample

SEEDS = range(42501001, 42501003)


def expand(theta):
    return torch.cat(
        [h.expand(width, 1, 4) for h, width in zip(theta, n.WIDTH, strict=True)]
    )


def pretrain(g, net, w, tied):
    x, truth = comparison(g, e.stream(g, 2048)[0])
    theta = torch.stack([a.mean(0) for a in net.w[n.K].split(n.WIDTH)])
    net.w[n.K] = expand(theta).clone()
    params = [
        v
        for k, v in net.w.items()
        if k.startswith(tuple(f"model.layers.{j}." for j in range(3))) and k != n.K
    ] + [w, theta if tied else net.w[n.K]]
    for v in params:
        v.requires_grad_(True)
    opt = torch.optim.Adam(params, lr=0.015)
    for _ in range(240):
        ids = torch.randint(len(x), (64,), generator=g)
        opt.zero_grad(set_to_none=True)
        if tied:
            net.w[n.K] = expand(theta)
        scores = net.layer(e.hidden(net, x[ids]), 2)[:, -1] @ w
        loss = F.softplus(-scores * truth[ids]).mean()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(params, 1.0)
        opt.step()
    opt.zero_grad(set_to_none=True)
    for v in params:
        v.requires_grad_(False)
    if tied:
        net.w[n.K] = expand(theta)


def reorder(net, head, test, w, h):
    mid = e.hidden(net, test["x"])
    alt = mid[:, e.AT] + test["f"] @ w
    prior = n.d.common(net, mid, e.AT)
    tool = n.d.step(net, alt, prior, True)[0] @ h
    ordinary = net.layer(mid, 2)[:, -1] @ head
    profile = n.tie(net)

    def norm(v):
        return net.norm(v) * net.w[n.P + "norm.weight"]

    history = norm(mid[:, e.AT - 3 : e.AT])
    past = [
        (weight, (history * kernel[None, :, None]).sum(1)) for weight, kernel in profile
    ]
    compact_tool = n.forward(net, alt, prior[0], norm(alt), past, True)[0] @ h
    compact_ordinary = n.compact(net, mid, mid, profile)[0][:, -1] @ head
    out = []
    for a, b in ((tool, compact_tool), (ordinary, compact_ordinary)):
        err = float((a - b).abs().max())
        assert torch.equal(a > 0, b > 0) and err < 1e-10
        out.append(err)
    return out


def experiment(seed, tied):
    rng = Random(seed)
    g, _, net, head = r.init(seed)
    pretrain(g, net, head, tied)
    tables = e.calibration(rng)
    w, h = e.fit(g, net, sample(g, rng, tables, e.TRAIN, 128))
    test = sample(g, rng, tables, range(8), 96)
    answer = e.evaluate(net, head, test, w, h)
    if tied:
        answer["errors"] = reorder(net, head, test, w, h)
    return answer


def study(seeds=SEEDS):
    torch.set_num_threads(1)
    return [
        {"seed": s, "free": experiment(s, False), "tied": experiment(s, True)}
        for s in seeds
    ]


if __name__ == "__main__":
    print(json.dumps(study(), sort_keys=True, allow_nan=False))
