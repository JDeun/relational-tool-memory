"""An exchangeable hidden read, immutable speech and late learned routing."""

import json
from functools import cache
from itertools import permutations
from random import Random

import rtm_repair_memodaydory_junglecrow as j
import rtm_repair_memodaydory_woodduck as t
import torch
import torch.nn.functional as F
from rtm_repair_memodaydory_woodduck import d, e, r

SEEDS = range(43501001, 43501004)


def learn(rng):
    codes = list(j.ALL)
    rng.shuffle(codes)
    train = []
    for _ in range(160):
        i = rng.randrange(5)
        v = j.task(*(rng.randrange(2) for _ in range(3)))
        train.append((i, v, v[codes[i]]))

    def errors(perm):
        return sum(v[perm[i]] != answer for i, v, answer in train)

    best = min((errors(perm), perm) for perm in permutations(j.ALL))
    return tuple(codes), best[1]


@cache
def policy(ids, v, limit, protect):
    options = []
    for y in (0, 1):
        if protect in ids and v[protect] != y:
            continue
        options.append((sum(v[k] != y for k in ids), 0, -1, y))
    if limit:
        for pos, (a, b) in j.split(ids):
            l = policy(a, v, limit - 1, protect)
            r = policy(b, v, limit - 1, protect)
            options.append((l[0] + r[0], len(ids) + l[1] + r[1], pos, -1))
    return min(options)


@cache
def route(code, mask, state, mapping, limit, safe):
    v = j.task(*state)
    values = tuple(v[k] for k in mapping)
    protect = mapping.index(0) if safe else -1
    ids = j.visible(code, mask)
    asks = 0
    while True:
        _, _, pos, y = policy(ids, values, limit - asks, protect)
        if pos < 0:
            return y, asks
        # Only one requested bit of the actual symbol enters the update.
        bit = j.CODES[code][pos]
        ids = tuple(k for k in ids if j.CODES[k][pos] == bit)
        asks += 1


def test_route(inputs, actual, mapping, limit, safe):
    hits = [0] * 5
    changed = [0, 0]
    calls = 0
    for c, u, b, truth, masks in inputs:
        for code, kind in enumerate(actual):
            mask = masks[code]
            y, ask = route(code, mask, (c, u, b), mapping, limit, safe)
            calls += ask
            hits[kind] += int(y == truth[kind])
            if kind == 0:
                for k, state in enumerate(((c, 1 - u, b), (c, u, 1 - b))):
                    changed[k] += int(
                        y != route(code, mask, state, mapping, limit, safe)[0]
                    )
    return {"hits": hits, "changed": changed, "calls": calls}


def compute(net, z, prior, f, key, arm, expand=False):
    if key == "scalar":
        return f.sum(1) * arm[0][0]
    if key == "linear":
        return f @ arm[0]
    w, h = arm
    if key == "shared":
        shift = (
            (f[:, :, None] * w[None]).sum(1) if expand else f.sum(1, keepdim=True) * w
        )
    else:
        shift = f @ w
    a = d.step(net, z + shift, prior, True)[0] @ h
    b = d.step(net, z - shift, prior, True)[0] @ h
    return 0.5 * (a - b)


def train(g, net, data):
    z, carry = t.context(net, data)
    w = 0.05 * r.rand(g, 4, 8)
    h = 0.05 * r.rand(g, 8)
    a = 0.05 * r.rand(g, 4)
    arms = {
        "odd": [w, h],
        "shared": [w.mean(0, keepdim=True).clone(), h.clone()],
        "linear": [a],
        "scalar": [a.mean().view(1)],
    }
    params = [p.requires_grad_(True) for arm in arms.values() for p in arm]
    opt = torch.optim.Adam(params, lr=0.05)
    for _ in range(96):
        ids = torch.randint(len(z), (64,), generator=g)
        f = data["f"][ids, r.coins(g, 64)]
        truth = data["t"][ids]
        prior = tuple(p[ids] for p in carry)
        opt.zero_grad(set_to_none=True)
        loss = 0.0
        for name, arm in arms.items():
            score = compute(net, z[ids], prior, f, name, arm)
            loss = (
                loss
                + F.softplus(-truth * score).mean()
                + 0.0002 * arm[0].square().sum()
            )
        loss.backward()
        opt.step()
    return {k: [p.detach() for p in a] for k, a in arms.items()}


def predict(net, arms, data):
    z, prior = t.context(net, data)
    err = 0.0
    out = []
    for phase in range(4):
        f = data["f"][:, phase]
        scores = {k: compute(net, z, prior, f, k, a) for k, a in arms.items()}
        scores["posterior"] = f.sum(1)
        other = compute(net, z, prior, f, "shared", arms["shared"], True)
        err = max(err, float((other - scores["shared"]).abs().max()))
        assert torch.equal(
            t.classify(other, data["tie"]), t.classify(scores["shared"], data["tie"])
        )
        out.append(scores)
    assert err < 1e-10
    for k in out[0]:
        assert all(torch.equal(out[i][k], out[i + 2][k]) for i in range(2))
    return {
        k: tuple(t.classify(s[k], data["tie"]) for s in out[:2]) for k in out[0]
    }, err


def experiment(seed):
    rng = Random(seed)
    cues = Random(seed + 8000)
    g, _, net, head = r.init(seed)
    t.pretrain(g, net, head, True)
    weights = train(g, net, t.make(g, rng, t.TRAIN, 128))
    test = t.make(g, rng, range(9), 96)
    pred, err = predict(net, weights, test)
    base = t.feedback(net, head, test)[0]
    general = int(((base > 0) == (test["y"] > 0)).sum())
    actual, mapping = learn(cues)
    masks = [
        tuple(tuple(int(cues.randrange(4) == 0) for _ in range(3)) for _ in range(5))
        for _ in range(len(base))
    ]

    def bits(x):
        return (x < 0).long().tolist()

    out = {}
    for key, (spoken, now) in pred.items():
        items = []
        given = [0] * 5
        for c, u, b, y, target, m in zip(
            bits(base),
            bits(spoken),
            bits(now),
            bits(test["y"]),
            bits(test["t"]),
            masks,
            strict=True,
        ):
            truth = j.task(y, u, target)
            leakfree = j.task(c, u, b)
            for i in j.ALL:
                given[i] += int(leakfree[i] == truth[i])
            items.append((c, u, b, truth, m))
        routes = {}
        for limit in (0, 1, 3):
            for mode in ("safe", "avg"):
                routes[mode + str(limit)] = test_route(
                    items, actual, mapping, limit, mode == "safe"
                )
        out[key] = {
            "before": t.rows(spoken, test),
            "after": t.rows(now, test),
            "edit": e.delta(now, spoken, test["t"]),
            "given": given,
            "routes": routes,
        }
    return {
        "seed": seed,
        "n": len(base),
        "general": general,
        "qualified": general * 4 >= len(base) * 3,
        "correct_map": actual == mapping,
        "err": err,
        "arms": out,
    }


def study(seeds=SEEDS):
    torch.set_num_threads(1)
    return [experiment(s) for s in seeds]


if __name__ == "__main__":
    print(json.dumps(study(), sort_keys=True, allow_nan=False))
