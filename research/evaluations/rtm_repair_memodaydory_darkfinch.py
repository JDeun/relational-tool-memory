"""One late clarification and a protected tool-only residual coordinate."""

import json
from copy import copy
from itertools import permutations
from random import Random

import rtm_repair_memodaydory_parrotlet as p
import torch
import torch.nn.functional as F
from rtm_repair_memodaydory_parrotlet import d, e, j, r, t
from rtm_repair_memodaydory_woodduck import expand, n

SEEDS = range(43701001, 43701003)


def pretrain(g, rng, net, w, tied=True):
    data = t.make(g, rng, range(9), 114)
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


def dictionary(rng):
    codes = list(j.ALL)
    rng.shuffle(codes)
    stable = [j.task(*s) for s in j.MASKS if s[1] == s[2]]
    candidates = [
        v
        for v in permutations(j.ALL)
        if all(a[v[i]] == a[codes[i]] for a in stable for i in j.ALL)
    ]
    assert len(candidates) == 2
    q = next(k for k in j.ALL if candidates[0][k] != candidates[1][k])
    values = j.task(0, 0, 1)
    heard = values[codes[q]]
    left = [v for v in candidates if values[v[q]] == heard]
    assert left == [tuple(codes)]
    return tuple(codes), candidates[0], left[0]


def isolate(net, data, a):
    z, prior = t.context(net, data)
    model = copy(net)
    model.w = net.w.copy()
    key = d.M + "out_proj.weight"
    model.w[key] = model.w[key].clone()
    model.w[key][-1].zero_()
    assert d.M + "out_proj.bias" not in model.w
    outputs = []
    for k in range(4):
        score = data["f"][:, k].sum(1) * a[0]
        query = torch.cat([z[:, :-1], score[:, None]], 1)
        y, carry = d.step(model, query, prior, True)
        assert carry is prior and torch.equal(y[:, -1], score)
        outputs.append(y)
    assert torch.equal(outputs[0], outputs[2]) and torch.equal(outputs[1], outputs[3])
    return tuple(t.classify(v[:, -1], data["tie"]) for v in outputs[:2])


def evaluate(answer, base, data, mapping):
    u, b = answer
    actual, before, after = mapping

    def bits(x):
        return (x < 0).long().tolist()

    hits = [[0] * 5 for _ in range(2)]
    for c, s, v, y, q in zip(
        bits(base), bits(u), bits(b), bits(data["y"]), bits(data["t"]), strict=True
    ):
        possible = j.task(c, s, v)
        truth = j.task(y, s, q)
        for k, kind in enumerate(actual):
            for row, dic in enumerate((before, after)):
                hits[row][kind] += int(possible[dic[k]] == truth[kind])
                if kind == 0:
                    assert (
                        j.task(c, 1 - s, v)[dic[k]] == j.task(c, s, 1 - v)[dic[k]] == c
                    )
    return {
        "before": t.rows(u, data),
        "after": t.rows(b, data),
        "different": int((u != b).sum()),
        "hits": hits,
        "edit": e.delta(b, u, data["t"]),
    }


def experiment(seed):
    rng = Random(seed)
    mapping = dictionary(Random(seed + 9000))
    g, _, net, head = r.init(seed)
    pretrain(g, rng, net, head)
    weights = p.train(g, net, t.make(g, rng, t.TRAIN, 128))
    data = t.make(g, rng, range(9), 96)
    base = t.feedback(net, head, data)[0]
    predictions, err = p.predict(net, weights, data)
    protected = isolate(net, data, weights["scalar"][0])
    assert all(
        torch.equal(x, y) for x, y in zip(protected, predictions["scalar"], strict=True)
    )
    predictions["protected"] = protected
    arms = {
        name: evaluate(predictions[name], base, data, mapping)
        for name in ("shared", "protected", "scalar", "posterior")
    }
    general = int((base.sign() == data["y"]).sum())
    return {
        "seed": seed,
        "qualified": general * 4 >= 3 * len(base),
        "general": general,
        "n": len(base),
        "correct_initial": mapping[0] == mapping[1],
        "arms": arms,
        "err": err,
    }


def study(seeds=SEEDS):
    torch.set_num_threads(1)
    return [experiment(s) for s in seeds]


if __name__ == "__main__":
    print(json.dumps(study(), sort_keys=True, allow_nan=False))
