"""Train paired intervention targets with both hit and probability rewards."""

import json

import numpy as np
import rtm_repair_memodaydory_pinegrovewren as c
import torch
from rtm_repair_memodaydory_pinegrovewren import a, b, f, info, lut, m, q, release, x

SEEDS = range(288901001, 288901009)
MODES = ("memory", "late", "off", "reverse", "hit", "hitlate")
from rtm_repair_memodaydory_dawnpalmchat import SHAPES, features, net


def choose(z, heads, tag):
    tabs, mass, base = z
    if tag == "off":
        mass = np.full_like(mass, 1 / 160)
    if tag == "reverse":
        mass = mass.reshape(4, 2, 10, 2)[:, :, ::-1, :].copy().reshape(mass.shape)
    late = tag in ("late", "hitlate")
    extra = net(
        torch.from_numpy(tabs),
        torch.from_numpy(mass),
        heads[int(late) + 2 * int(tag in ("hit", "hitlate"))],
        not late,
    )
    return info.first(base + extra.numpy())


class Rule:
    def __init__(self, tick, tag, heads):
        self.tick, self.tag, self.heads = tick, tag, heads
        self.feature = None

    def __call__(self, s, pre, masks, p, bits, signs):
        if len(signs) + 1 != self.tick:
            return x.select(p)
        pair = (bits[:2].index(bits[2]), 2)
        self.feature = features(s, pre, masks, p, pair)
        i = (
            self.tag
            if isinstance(self.tag, int)
            else choose(self.feature, self.heads, self.tag)
        )
        return pair[i]


def example(seed, i, k, coef):
    tick = c.tick_for(seed, k)
    rules = [Rule(tick, j, None) for j in (0, 1)]
    paths = {}
    for tag, rule in zip(("memory", "other"), rules, strict=True):
        stream = x.release(
            seed, k, q.u.KINDS[(i + k) % 4], (i + k) % 8 >= 4, x.truth(seed, k)
        )
        paths[tag] = m.live(stream, k % 2, coef, tag, rule)
    a0, a1 = paths.values()
    assert c.same_path(a0[: tick - 1], a1[: tick - 1])
    assert (
        a0[tick - 1].row[6] == a1[tick - 1].row[6]
        and a0[tick - 1].row[2] != a1[tick - 1].row[2]
    )
    z = rules[0].feature
    assert all(np.array_equal(u, v) for u, v in zip(z, rules[1].feature, strict=True))
    rows, _ = c.grade(paths, [False] * 24)

    def earned(key):
        return sum(int(all(r[0][key])) for r in rows[tick : tick + 3])

    def reward(key):
        return -sum(r[3]["brier_" + key] for r in rows[tick : tick + 3]) / 2e9

    return (
        z[0],
        z[1],
        (reward("other") - reward("memory"), earned("other") - earned("memory")),
    )


@torch.enable_grad()
def learn(first, coef, n=8):
    examples = [example(first + i, i, k, coef) for i in range(n) for k in range(8)]
    tabs, mass, y = [torch.from_numpy(np.stack(t)) for t in zip(*examples, strict=True)]
    rng = a.stream(first, 124, 0)
    init = [
        torch.from_numpy(rng.normal(size=shape) / np.sqrt(shape[0])) for shape in SHAPES
    ]
    heads = []
    for col, early in ((0, True), (0, False), (1, True), (1, False)):
        params = [v.clone().requires_grad_() for v in init]
        opt = torch.optim.Adam(params, lr=0.02)
        for _ in range(48):
            opt.zero_grad()
            out = net(tabs, mass, params, early)
            loss = ((out[:, 1] - out[:, 0] - y[:, col]) ** 2).mean()
            loss.backward()
            opt.step()
        heads.append([v.detach() for v in params])
    return heads, y.tolist()


def run(seed, k, kind, interrupt, weights, model, bank, models, heads):
    tick = c.tick_for(seed, k)
    rules = {tag: Rule(tick, tag, heads) for tag in MODES}
    rules.update(
        instant=c.Check(tick, "instant", False),
        gain=c.Check(tick, "memory", False),
        greedy=None,
    )

    def stream():
        return release(seed, k, kind, interrupt, x.truth(seed, k))

    paths = {
        tag: m.live(stream(), k % 2, models[1], tag, rule)
        for tag, rule in rules.items()
    }
    n = tick - 1
    for tag in rules:
        if tag == "greedy":
            continue
        assert paths[tag][n].row[6] == paths["memory"][n].row[6]
        if paths[tag][n].row[2] == paths["memory"][n].row[2]:
            assert c.same_path(paths[tag], paths["memory"])
    for tag in MODES:
        assert all(
            np.array_equal(l, r)
            for l, r in zip(rules["memory"].feature, rules[tag].feature, strict=True)
        )
    damage = c.prepare(
        paths, tick, weights, model, bank, models[1], q.v.c.pivot(seed, k)
    )
    return c.summarize(paths, damage, kind, interrupt, tick)


def batch(seed, idx, weights, model, bank, models, heads):
    return [
        run(
            seed,
            k,
            q.u.KINDS[(idx + k) % 4],
            (idx + k) % 8 >= 4,
            weights,
            model,
            bank,
            models,
            heads,
        )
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
        batch(s, i, weights, model, bank, models, heads) for i, s in enumerate(seeds)
    ]
    assert before == f.snapshot(weights)
    return {
        "version": a.version(),
        "batches": reports,
        "fit": [t.tolist() for t in models],
        "heads": [[v.tolist() for v in head] for head in heads],
        "rewards": y,
    }


if __name__ == "__main__":
    print(json.dumps(study(SEEDS), sort_keys=True, allow_nan=False))
