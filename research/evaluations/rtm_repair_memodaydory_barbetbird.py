"""Selective signed query processing under competing tool populations."""

import json
from random import Random

import rtm_repair_memodaydory_piedfalcon as s
import rtm_repair_memodaydory_woodduck as t
import torch
import torch.nn.functional as F
from rtm_repair_memodaydory_piedfalcon import m
from rtm_repair_memodaydory_woodduck import d, e, expand, n, r

D = r.D
SEEDS = range(44101001, 44101004)


def features(state, i, x):
    stats = m.factors(state)
    return [x * a[i] / sum(v[0] for v in stats) for _, a, _ in stats]


def make(g, rng, count):
    x, y = t.stream(g, 8 * count)
    x[:, 7, 4] = 0.0
    f = []
    direct = []
    labels = []
    dirs = []
    signs = []
    events = []
    questions = []
    for env in m.KEYS:
        for _ in range(count):
            item = s.case(rng, env)
            memory, trace = s.repair(item, m.MIX)
            assert len(memory) == 6
            for i in item[2]:
                sign = item[1][-1][i][0]
                signs.append(sign)
                events.append([[a - b, a + b - 1] for a, b in trace[0][0]])
                questions.append([float(i == j) for j in m.K] + [0.0, sign])
                f.append([features(row[0], i, sign) for row in trace])
                direct.append([sign * m.actions(row[0], m.MIX)[i] for row in trace])
                dirs.append(item[0][i])
            labels.extend(s.inspect(item))

    def vec(a):
        return torch.tensor(a, dtype=D)

    x[:, 2:6, 4:6] = vec(events)
    x[:, 6, :6] = vec(questions)
    return {
        "x": x,
        "y": y,
        "f": vec(f),
        "t": vec(labels),
        "tie": vec(signs),
        "direct": vec(direct),
        "dirs": vec(dirs),
    }


def pretrain(g, rng, net, w, tied=True):
    data = make(g, rng, 256)
    x, truth = data["x"][:2048], data["y"][:2048]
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
    for _ in range(256):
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


def bound(net, h):
    assert d.M + "out_proj.bias" not in net.w
    c = net.w[d.M + "norm.weight"] * (net.w[d.M + "out_proj.weight"].T @ h)
    return 2 * c.reshape(2, 4).norm(dim=1).sum()


def read(net, z, prior, f, w, h):
    def branch(v):
        out, carry = d.step(net, v, prior, True)
        assert carry is prior
        return out

    shift = f @ w
    return (branch(z + shift) - branch(z - shift)) @ h * 0.5


def selective(net, z, prior, f, w, h):
    center = f @ (w @ h)
    size = bound(net, h)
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

    return {k: measure(k) for k in answer[0]}, cost[:2]


def experiment(seed):
    g, _, net, head = r.init(seed)
    rng = Random(seed)
    pretrain(g, rng, net, head)
    weights = t.train(g, net, make(g, rng, 128))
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
