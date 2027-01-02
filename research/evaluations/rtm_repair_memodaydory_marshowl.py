"""Budget the nonlinear contribution of a reversible relation query."""

import json
from random import Random

import rtm_repair_memodaydory_barbetbird as base
import torch
import torch.nn.functional as F
from rtm_repair_memodaydory_barbetbird import e, make, pretrain, r, t

SEEDS = range(44301001, 44301004)
SCALE = 1 / 16


def read(net, z, prior, f, w, h):
    center = f @ (w @ h)
    return center + SCALE * (base.read(net, z, prior, f, w, h) - center)


def train(g, net, data):
    z, carry = t.context(net, data)
    w = 0.05 * r.rand(g, 4, 8)
    h = 0.05 * r.rand(g, 8)
    a = 0.05 * r.rand(g, 4)
    params = [p.requires_grad_(True) for p in (w, h, a)]
    opt = torch.optim.Adam(params, lr=0.05)
    for _ in range(96):
        ids = torch.randint(len(z), (64,), generator=g)
        f = data["f"][ids, r.coins(g, 64)]
        label = data["t"][ids]
        prior = tuple(p[ids] for p in carry)
        opt.zero_grad(set_to_none=True)
        scores = read(net, z[ids], prior, f, w, h)
        loss = (
            F.softplus(-label * scores).mean()
            + F.softplus(-label * (f @ a)).mean()
            + 0.0002 * (w.square().sum() + a.square().sum())
        )
        loss.backward()
        opt.step()
    return {"odd": [w.detach(), h.detach()], "linear": [a.detach()]}


def selective(net, z, prior, f, w, h):
    center = f @ (w @ h)
    size = SCALE * base.bound(net, h)
    zero = (f == 0).all(1)
    skip = center.abs() > size + 1.0e-10
    ids = torch.where(~(skip | zero))[0]
    out = center.clone()
    if len(ids):
        out[ids] = read(net, z[ids], tuple(v[ids] for v in prior), f[ids], w, h)
    return out, {
        "bound": float(size),
        "skipped": int(skip.sum()),
        "zeros": int(zero.sum()),
        "fallback": len(ids),
    }


def evaluate(net, weights, data):
    z, prior = t.context(net, data)
    w, h = weights["odd"]
    answer = []
    cost = []
    for k in range(4):
        f = data["f"][:, k]
        full = read(net, z, prior, f, w, h)
        short, counts = selective(net, z, prior, f, w, h)
        assert (full - f @ (w @ h)).abs().max() <= counts["bound"] + 1.0e-10

        def pred(score, tie=data["tie"]):
            return t.classify(score, tie)

        assert torch.equal(pred(full), pred(short))
        answer.append(
            {
                "odd": pred(full),
                "center": pred(f @ (w @ h)),
                "folded": pred(short),
                "linear": pred(f @ weights["linear"][0]),
                "posterior": data["direct"][:, k],
                "pool": data["tie"],
                "reverse": pred(-full),
                "zero": pred(0.0 * full),
            }
        )
        cost.append(counts)
    assert cost[:2] == cost[2:] and torch.equal(data["f"][:, :2], data["f"][:, 2:])
    for k in (0, 1):
        for key, v in answer[k].items():
            assert torch.equal(v, answer[k + 2][key])

    def measure(name):
        u, b = answer[0][name], answer[1][name]
        before, hit = u == data["t"], b == data["t"]
        ref = answer[1]["posterior"] == data["t"]
        return {
            "env": hit.view(4, -1).sum(1).tolist(),
            "pair": hit.view(4, -1, 2).all(2).sum(1).tolist(),
            "direction": [
                [int(hit[data["dirs"] == a].sum()), int((data["dirs"] == a).sum())]
                for a in (1, -1, 0)
            ],
            "fix": int((hit & ~ref).sum()),
            "lost": int((ref & ~hit).sum()),
            "change": int((b != u).sum()),
            "old": int(before.sum()),
            "new": int(hit.sum()),
        }

    for i in (0, 1):
        ref = answer[i]["center"] == data["t"]
        hit = answer[i]["odd"] == data["t"]
        cost[i].update(
            fix=(hit & ~ref).view(4, -1).sum(1).tolist(),
            lost=(ref & ~hit).view(4, -1).sum(1).tolist(),
        )
        assert int((hit != ref).sum()) <= cost[i]["fallback"]
    return {k: measure(k) for k in answer[0]}, cost[:2]


def experiment(seed):
    g, _, net, head = r.init(seed)
    rng = Random(seed)
    pretrain(g, rng, net, head)
    weights = train(g, net, make(g, rng, 128))
    data = make(g, rng, 128)
    score = net.layer(e.hidden(net, data["x"]), 2)[:, -1] @ head
    arms, cost = evaluate(net, weights, data)
    assert torch.equal(score, net.layer(e.hidden(net, data["x"]), 2)[:, -1] @ head)
    return {
        "seed": seed,
        "arms": arms,
        "cost": cost,
        "general": int((score.sign() == data["y"]).sum()),
        "n": len(score),
    }


def study(seeds=SEEDS):
    torch.set_num_threads(1)
    return [experiment(seed) for seed in seeds]


if __name__ == "__main__":
    print(json.dumps(study(), sort_keys=True, allow_nan=False))
