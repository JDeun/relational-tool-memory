"""Learn the later value of a request from paired, repeated interventions."""

import json

import numpy as np
import rtm_repair_memodaydory_pinegrovewren as c
import rtm_repair_memodaydory_silverfirchat as h
import torch
from rtm_repair_memodaydory_dawnpalmchat import rotate
from rtm_repair_memodaydory_silverfirchat import TICKS, a, d, info, m, q, r, x
from rtm_repair_memodaydory_springislewren import b, f, lut

SEEDS = range(290501001, 290501009)
SHAPES = ((4, 8), (8,), (4, 8), (8,), (16, 8), (8,), (8,))
NEURAL = ("memory", "late", "exchange_history", "collapse", "compressed")


def project(states, pre, masks, pair, agree, coef):
    w, u, v = h.transport(states, pre, masks, pair, agree, coef)

    def arrange(x):
        return x.transpose(0, 1, 2, 4, 3, 5).reshape(len(states), 2, 2, 10, 4)

    return w, arrange(u), arrange(v)


def network(w, u, v, weights, early):
    a, b, c, d, e, f, g = weights
    t = torch.log1p(40 * u) @ a + b
    r = torch.log1p(40 * v) @ c + d
    y = torch.tanh(rotate(t, r)) if early else rotate(torch.tanh(t), torch.tanh(r))
    return ((torch.tanh(y @ e + f) @ g).mean(-1) * w).sum(-1)


def extract(s, pre, masks, p, bits, signs, coef):
    pair = (bits[:2].index(bits[2]), 2)
    agree = d.match([*signs, bits[2]])
    w, u, v = project(h.alternatives(s), pre, masks, pair, agree, coef)
    base = p.sum(0).max(2).sum(1)[list(pair)]
    return pair, (w, u, v), base


class Plan:
    def __init__(self, coef, forced=None, tag=None, heads=None):
        self.coef, self.forced, self.tag, self.heads = coef, forced, tag, heads
        self.traces = []

    def __call__(self, s, pre, masks, p, bits, signs):
        n = len(signs) + 1
        if n not in TICKS:
            return x.select(p)
        pair, data, base = extract(s, pre, masks, p, bits, signs, self.coef)
        self.traces.append((data, base))
        if self.forced is not None:
            return pair[self.forced[TICKS.index(n)]]
        model = {"late": 1, "compressed": 2}.get(self.tag, 0)
        state = {"exchange_history": 1, "collapse": 2, "compressed": 2}.get(self.tag, 0)
        z = [torch.from_numpy(v[state]) for v in data]
        bonus = network(*z, self.heads[model], model != 1).numpy()
        return pair[info.first(base + bonus)]


def training(seed, i, k, coef):
    random = a.stream(seed, 128, k).integers(2, size=5)

    def events():
        return x.release(
            seed, k, q.u.KINDS[(i + k) % 4], (i + k) % 8 >= 4, x.truth(seed, k)
        )

    main = Plan(coef, random)
    path = m.live(events(), k % 2, coef, "memory", main)
    logs = {"memory": path}
    for j, t in enumerate(TICKS):
        other = random.copy()
        other[j] ^= 1
        plan = Plan(coef, other)
        alt = m.live(events(), k % 2, coef, "alt" + str(j), plan)
        assert c.same_path(path[: t - 1], alt[: t - 1])
        assert (
            path[t - 1].row[6] == alt[t - 1].row[6]
            and path[t - 1].row[2] != alt[t - 1].row[2]
        )
        assert all(
            np.array_equal(u, v)
            for u, v in zip(main.traces[j][0], plan.traces[j][0], strict=True)
        )
        logs["alt" + str(j)] = alt
    rows, _ = c.grade(logs, [False] * 24)
    examples = []
    for j, t in enumerate(TICKS):

        def earned(tag, t=t):
            return -sum(q[3]["brier_" + tag] for q in rows[t : t + 3]) / 2e9

        y = (1 - 2 * int(random[j])) * (earned("alt" + str(j)) - earned("memory"))
        examples.append((*main.traces[j][0], y))
    return examples


@torch.enable_grad()
def learn(first, coef, n=4):
    examples = [
        v for i in range(n) for k in range(8) for v in training(first + i, i, k, coef)
    ]
    w, u, v, y = [torch.from_numpy(np.stack(g)) for g in zip(*examples, strict=True)]
    rng = a.stream(first, 129, 0)
    start = [
        torch.from_numpy(rng.normal(size=shape) / np.sqrt(shape[0])) for shape in SHAPES
    ]
    heads = []
    for index, early in ((0, True), (0, False), (2, True)):
        weights = [t.clone().requires_grad_() for t in start]
        opt = torch.optim.Adam(weights, lr=0.02)
        for _ in range(48):
            opt.zero_grad()
            actions = network(w[:, index], u[:, index], v[:, index], weights, early)
            loss = ((actions[:, 1] - actions[:, 0] - y) ** 2).mean()
            loss.backward()
            opt.step()
        heads.append([z.detach() for z in weights])
    return heads, y.tolist()


def choices(coef, heads):
    rules = {tag: Plan(coef, tag=tag, heads=heads) for tag in NEURAL}
    rules.update(
        prospect=h.Probe("memory", coef),
        current=h.Probe("current", coef),
        instant=h.Probe("instant", coef),
        greedy=None,
    )
    return rules


def run(seed, k, kind, interrupt, coef, heads, controls):
    rules = choices(coef, heads)
    paths = h.evaluate(seed, k, kind, interrupt, coef, rules)
    return r.report(paths, seed, k, kind, interrupt, seed, coef, controls)


def batch(seed, i, coef, heads, controls):
    return [
        run(seed, k, q.u.KINDS[(i + k) % 4], (i + k) % 8 >= 4, coef, heads, controls)
        for k in range(8)
    ]


def study(seeds):
    weights, _ = f.develop(seeds[0] + 30000, 4)
    before = f.snapshot(weights)
    model = b.reader(seeds[0] + 40000, weights)
    bank = lut.catalog(weights)
    models = m.fit(seeds[0] + 50000)
    heads, y = learn(seeds[0] + 60000, models[1])
    reports = [
        batch(seed, i, models[1], heads, (weights, model, bank))
        for i, seed in enumerate(seeds)
    ]
    assert before == f.snapshot(weights)
    return {
        "version": a.version(),
        "batches": reports,
        "fit": [v.tolist() for v in models],
        "heads": [[w.tolist() for w in group] for group in heads],
        "y": y,
    }


if __name__ == "__main__":
    print(json.dumps(study(SEEDS), sort_keys=True, allow_nan=False))
