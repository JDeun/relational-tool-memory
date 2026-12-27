"""Order-aware shared recurrent reader and frozen-backbone intervention."""

import json
from functools import cache
from random import Random

import rtm_repair_memodaydory_mountainwren as f
import torch
import torch.nn.functional as F
from rtm_repair_memodaydory_barbetbird import D, d, e, expand, n, r, t
from rtm_repair_memodaydory_hermitbird import Tool

SEEDS = range(44901001, 44901004)
MODES = ("dedicated", "adapter", "one", "bag", "last")


def draw(rng, k):
    kind = rng.choice(f.TYPES)
    h = rng.choice(f.m.SIGNS)
    inspect = rng.randrange(2)
    events = []
    raw = []

    def noise():
        return -1 if rng.randrange(4) == 0 else 1

    for j in range(5):
        previous = h
        if j and rng.randrange(8) < k:
            h = -h
        event = []
        future = []
        for i, c in enumerate(kind):
            x = rng.choice(f.m.SIGNS)
            tool = Tool(c, h, noise(), noise(), noise())
            report = tool.execute(x)
            if j == 4:
                future.append(x * tool.verify())
            else:
                v = x * tool.verify() if j in (1, 3) and i == inspect else 0
                raw.append((i, x, report, v * x))
                event.append((x * report, "V" if v else "N", v))
        if j < 4:
            events.append(tuple(event))
    return tuple(events), tuple(raw), future, kind, int(previous != h)


def flip(log):
    (a, act, o), b = log[2]
    return log[:2] + (((-a, act, o), b),) + log[3:]


@cache
def estimates(log):
    table = f.mix(log)
    return f.decisions(table) + f.decisions(f.masses(log, 1))


def general(g, size):
    x, y = t.stream(g, size)
    x[:, 7, 4] = 0.0
    x[:, 2:6, 4:6] = 0.0
    return x, y


def make(g, rng, count, train=False):
    x, y = general(g, 4 * count)
    features = []
    truth = []
    causes = []
    changes = []
    direct = []
    for k in f.RATES:
        for _ in range(count):
            log, raw, future, kind, changed = draw(rng, k)
            assert len(raw) == 8 and sum(int(a[-1] != 0) for a in raw) == 2
            before = flip(log)
            phases = (before, log, flip(log), flip(flip(log)))
            assert phases[0] == phases[2] and phases[1] == phases[3]
            info = [estimates(v) for v in phases] if not train else []
            for i in range(2):
                features.append(
                    [
                        [
                            [row[i][0], row[1 - i][0], row[i][2], row[1 - i][2]]
                            for row in seq
                        ]
                        for seq in phases
                    ]
                )
                if not train:
                    direct.append([[pair[i] for pair in z] for z in info])
                causes.append(int(kind[i] == "M"))
                changes.append(changed)
                truth.append(future[i])

    def vec(v):
        return torch.tensor(v, dtype=D)

    return {
        "x": x,
        "y": y,
        "log": vec(features),
        "truth": vec(truth),
        "cause": vec(causes),
        "change": vec(changes),
        "direct": vec(direct),
    }


def pretrain(g, rng, net, w, tied=True):
    x, truth = general(g, 2048)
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


def context(net, data):
    z, prior = t.context(net, data)
    return z.repeat_interleave(2, dim=0), tuple(
        p.repeat_interleave(2, dim=0) for p in prior
    )


def encode(mode, theta, events):
    a, b, c, _, _ = theta
    if mode == "one":
        events = events * events.new_tensor([1.0, 0.0, 1.0, 0.0])
    if mode == "last":
        events = events[:, -1:]
    if mode == "bag":
        events = events.sum(1, keepdim=True)
    h = events.new_zeros(len(events), 8)
    for x in events.unbind(1):
        h = torch.tanh(x @ a + h @ b + c)
    return h


def read(mode, theta, events, net=None, z=None, prior=None, direct=False):
    h = encode(mode, theta, events)
    u, v = theta[-2:]
    if mode != "adapter":
        return (h * u).sum(1) + v if direct else h @ u + v

    def branch(q):
        return d.step(net, q, prior, not direct)[0]

    return ((branch(z + h) - branch(z - h)) @ u) * 0.5 + v


def train(g, net, data):
    z, carry = context(net, data)
    init = [0.22 * r.rand(g, *shape) for shape in ((4, 8), (8, 8), (8,), (8,), (1,))]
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
            score = read(mode, theta, events, net, z[ids], prior)
            loss = (
                loss
                + F.softplus(-score * target).mean()
                + 0.0002 * sum(p.square().sum() for p in theta)
            )
        loss.backward()
        opt.step()
    return {k: [p.detach() for p in theta] for k, theta in arms.items()}


def classify(v):
    return torch.where(v >= 0, 1.0, -1.0).to(D)


def measure(u, v, data):
    truth = data["truth"]
    hit = v == truth
    before = u == truth
    ref = data["direct"][:, 1, 0] == truth

    def group(mask):
        return [int(hit[mask].sum()), int(mask.sum())]

    return {
        "old": int(before.sum()),
        "new": int(hit.sum()),
        "swaps": int((v != u).sum()),
        "fix": int((hit & ~ref).sum()),
        "lost": int((~hit & ref).sum()),
        "cause": [group(data["cause"] == i) for i in range(2)],
        "shift": [group(data["change"] == i) for i in range(2)],
        "env": hit.view(4, -1).sum(1).tolist(),
        "pair": hit.view(4, -1, 2).all(2).sum(1).tolist(),
    }


def evaluate(net, arms, data):
    z, prior = context(net, data)
    phases = []
    internal = []
    for j in range(4):
        events = data["log"][:, j]
        scores = {
            k: data["direct"][:, j, i]
            for i, k in enumerate(("mixture", "joint", "fixed", "fixed_joint"))
        }
        scores["positive"] = torch.ones_like(data["truth"])
        saved = {}
        for mode, theta in arms.items():
            inputs = (net, z, prior) if mode == "adapter" else ()
            raw = read(mode, theta, events, *inputs)
            saved[mode] = encode(mode, theta, events)
            scores[mode] = classify(raw)
            scores[mode + "_negative"] = classify(-raw)
            alt = read(mode, theta, events, *inputs, direct=True)
            assert torch.equal(scores[mode], classify(alt))
        phases.append(scores)
        internal.append(saved)
    for seq in (phases, internal):
        for j in (0, 1):
            for k, a in seq[j].items():
                assert torch.equal(a, seq[j + 2][k])
    return {k: measure(phases[0][k], v, data) for k, v in phases[1].items()}


def experiment(seed):
    g, _, net, head = r.init(seed)
    rng = Random(seed)
    pretrain(g, rng, net, head)
    arms = train(g, net, make(g, rng, 256, True))
    data = make(g, rng, 128)

    def ordinary():
        return net.layer(e.hidden(net, data["x"]), 2)[:, -1] @ head

    base = ordinary()
    rows = evaluate(net, arms, data)
    assert torch.equal(base, ordinary())
    return {
        "seed": seed,
        "general": int((base.sign() == data["y"]).sum()),
        "n": len(base),
        "sizes": {k: sum(p.numel() for p in theta) for k, theta in arms.items()},
        "arms": rows,
    }


def study(seeds=SEEDS):
    torch.set_num_threads(1)
    return [experiment(s) for s in seeds]


if __name__ == "__main__":
    print(json.dumps(study(), sort_keys=True, allow_nan=False))
