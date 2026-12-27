"""Defer the general branch without losing query-dependent event details."""

import json
from functools import cache
from random import Random

import rtm_repair_memodaydory_palmwarbler as p
import rtm_repair_memodaydory_plainmartin as a
import torch
import torch.nn.functional as F
from rtm_repair_memodaydory_palmwarbler import D, Tool, e, expand, f, n, r, t

SEEDS = range(45101001, 45101004)
MODES = ("dedicated", "adapter", "bag", "last")


@cache
def policy():
    first, last, _ = a.resolve(0)
    a.paths.cache_clear()
    f.block.cache_clear()
    return first, last


def draw(rng, k):
    first, last = policy()
    kind = rng.choice(f.TYPES)
    h = rng.choice(f.m.SIGNS)

    def noise():
        return -1 if rng.randrange(4) == 0 else 1

    events = ()
    raw = []
    for j in range(5):
        previous = h
        if j and rng.randrange(8) < k:
            h = -h
        tools = []
        observed = []
        for i, c in enumerate(kind):
            x = rng.choice(f.m.SIGNS)
            tool = Tool(c, h, noise(), noise(), noise())
            y = tool.execute(x)
            tools.append((x, tool))
            observed.append((x * y * (-1 if j == 2 and i == 0 else 1), "N", 0))
            if j < 4:
                raw.append((i, x, y))
        if j == 4:
            return (
                events,
                raw,
                [x * u.verify() for x, u in tools],
                kind,
                int(previous != h),
            )
        action = {1: first, 3: last}.get(j, {}).get(events + (tuple(observed),), "NN")
        assert (action != "NN") == (j in (1, 3))
        for i, act in enumerate(action):
            x, tool = tools[i]
            if act != "N":
                o = x * tool.verify() if act == "V" else tool.clamp()
                observed[i] = (observed[i][0], act, o)
        events += (tuple(observed),)
    raise AssertionError


def feature(row, i):
    a, b = row[i], row[1 - i]
    return [a[0], b[0]] + [
        o * int(kind == tag) for tag in ("V", "C") for _, kind, o in (a, b)
    ]


def annotate(x, logs):
    data = x.clone()
    data[:, 2:6, 4:6] = logs[:, :, :2]
    data[:, 2:6, 6:8] = logs[:, :, 2:4] + 2 * logs[:, :, 4:6]
    return data


def general(g, size):
    x, _ = t.stream(g, size)
    x[:, 7, 4] = 0.0
    x[:, :6, :2] = 0.0
    x[:, 0, 0] = 2.0
    x[:, 3, 1] = 2.0
    x[:, 3, 2] = r.rand(g, size)
    group = torch.arange(size) % 2
    x[:, -1, :2] = F.one_hot(group, 2).to(D) * 2
    value = x[torch.arange(size), group * 3, 2]
    return x, (value - x[:, -1, 2]).sign()


def make(g, rng, count, train=False):
    x, y = general(g, 4 * count)
    vectors = []
    truth = []
    causes = []
    changes = []
    direct = []
    for k in f.RATES:
        for _ in range(count):
            old, raw, target, classes, change = draw(rng, k)
            clean = p.flip(old)
            assert [v[0] for row in clean for v in row] == [
                x0 * y0 for _, x0, y0 in raw
            ]
            phases = (old, clean, p.flip(clean), p.flip(p.flip(clean)))
            info = [] if train else [p.estimates(v) for v in phases]
            for i in range(2):
                vectors.append([[feature(row, i) for row in log] for log in phases])
                if not train:
                    direct.append([[pair[i] for pair in pred] for pred in info])
                truth.append(target[i])
                causes.append(int(classes[i] == "M"))
                changes.append(change)

    def vec(v):
        return torch.tensor(v, dtype=D)

    logs = vec(vectors)
    return {
        "prefix": x,
        "x": annotate(x, logs[::2, 1]),
        "y": y,
        "log": logs,
        "truth": vec(truth),
        "cause": vec(causes),
        "change": vec(changes),
        "direct": vec(direct),
    }


def pretrain(g, rng, net, w, tied=True):
    sample = make(g, rng, 512, True)
    x, truth = sample["x"], sample["y"]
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
    for _ in range(320):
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


def train(g, net, data):
    z, carry = p.context(net, data)
    init = [0.22 * r.rand(g, *shape) for shape in ((6, 8), (8, 8), (8,), (8,), (1,))]
    arms = {k: [a.clone().requires_grad_() for a in init] for k in MODES}
    opt = torch.optim.Adam([p for theta in arms.values() for p in theta], lr=0.025)
    for _ in range(192):
        ids = torch.randint(len(z), (64,), generator=g)
        events = data["log"][ids, 1]
        target = data["truth"][ids]
        prior = tuple(v[ids] for v in carry)
        opt.zero_grad(set_to_none=True)
        loss = 0.0
        for mode, theta in arms.items():
            score = p.read(mode, theta, events, net, z[ids], prior)
            loss = (
                loss
                + F.softplus(-score * target).mean()
                + 0.0002 * sum(p.square().sum() for p in theta)
            )
        loss.backward()
        opt.step()
    return {k: [p.detach() for p in theta] for k, theta in arms.items()}


def evaluate(net, arms, data):
    phases = []
    hidden = []
    for j in range(4):
        events = data["log"][:, j]
        x = annotate(data["prefix"], events[::2])
        z, prior = p.context(net, {"x": x})
        scores = {
            k: data["direct"][:, j, i]
            for i, k in enumerate(("mixture", "joint", "fixed", "fixed_joint"))
        }
        scores["positive"] = torch.ones_like(data["truth"])
        saved = {}
        for mode, theta in arms.items():
            args = (net, z, prior) if mode == "adapter" else ()
            raw = p.read(mode, theta, events, *args)
            saved[mode] = p.encode(mode, theta, events)
            scores[mode] = p.classify(raw)
            scores[mode + "_negative"] = p.classify(-raw)
            assert torch.equal(
                scores[mode],
                p.classify(p.read(mode, theta, events, *args, direct=True)),
            )
        phases.append(scores)
        hidden.append(saved)
    for values in (phases, hidden):
        for j in (0, 1):
            for k, v in values[j].items():
                assert torch.equal(v, values[j + 2][k])
    return {k: p.measure(phases[0][k], v, data) for k, v in phases[1].items()}


def serve(net, head, data, theta):
    x, y = data["x"], data["y"]

    def general_only(v):
        return net.layer(e.hidden(net, v), 2)[:, -1] @ head

    full = general_only(x)
    erased = x.clone()
    erased[:, 3, 2] = 0.0
    other = x.clone()
    other[:, 3, 2] *= -1
    truth = y.clone()
    truth[1::2] = (other[1::2, 3, 2] - other[1::2, -1, 2]).sign()

    def hits(v, gold):
        return (v.sign() == gold).view(-1, 2).sum(0).tolist()

    requests = []
    for rate in (0, 1, 2, 4):
        ids = torch.where(torch.arange(len(x)) // 2 % 4 < rate)[0]
        tool = p.classify(p.read("dedicated", theta, data["log"][:, 1]))
        assert int((tool == data["truth"]).sum()) == data["hits"]
        err = 0.0
        if len(ids):
            scores = general_only(x[ids])
            err = float((scores - full[ids]).abs().max())
            assert err < 1.0e-10 and torch.equal(scores.sign(), full[ids].sign())
        requests.append(
            {
                "records": len(ids),
                "error": err,
                "layer_positions": len(ids) * x.shape[1] * 3,
            }
        )
    cf = general_only(other)
    return {
        "general": hits(full, y),
        "erased": hits(general_only(erased), y),
        "counter": hits(cf, truth),
        "flips": int((y != truth).sum()),
        "recovered": int(
            ((y != truth) & (full.sign() == y) & (cf.sign() == truth)).sum()
        ),
        "spurious": int((full[::2].sign() != cf[::2].sign()).sum()),
        "requests": requests,
    }


def experiment(seed):
    rng = Random(seed)
    g, _, net, head = r.init(seed)
    pretrain(g, rng, net, head)
    arms = train(g, net, make(g, rng, 256, True))
    data = make(g, rng, 128)
    rows = evaluate(net, arms, data)
    data["hits"] = rows["dedicated"]["new"]
    return dict(
        seed=seed,
        n=len(data["y"]),
        arms=rows,
        **serve(net, head, data, arms["dedicated"]),
    )


def study(seeds=SEEDS):
    torch.set_num_threads(1)
    return [experiment(seed) for seed in seeds]


if __name__ == "__main__":
    print(json.dumps(study(), sort_keys=True, allow_nan=False))
