"""Learn the reliability of operation contexts from randomly chosen retests."""

import json

import numpy as np
import rtm_repair_memodaydory_cedarplover as d

f = d.f
SEEDS = range(59601001, 59601003)
ENV = (
    (5, 0.3, 0.3, 0.0, False),
    (6, 0.5, 0.5, 0.5, False),
    (7, 0.7, 1.0, 0.9, False),
    (8, 0.75, 1.3, 0.5, True),
)
RISK = np.array([1.0, 12.0, 12.0, 1.0])


def generate(rng, env):
    tags = rng.integers(4, size=8)
    u = RISK[tags ^ (int(env[4]))]
    original, label = f.packet(rng, env[:3])
    j = int(rng.choice(8, p=u / u.sum())) + 1 if rng.random() < env[3] else 0
    return (f.edit(original, j), tags), (j, label)


def training(rng, n):
    def sample():
        env = (
            int(rng.integers(5, 8)),
            rng.uniform(0.1, 0.9),
            rng.uniform(0.2, 1.5),
            0.5,
            False,
        )
        data, (j, _) = generate(rng, env)
        ix = rng.choice(8, 2, replace=False)
        return data, ix, (ix + 1 == j)

    data, ix, y = zip(*(sample() for _ in range(n)), strict=True)
    return data, np.stack(ix), np.stack(y)


def histogram(data, ix, y):
    tags = np.stack([t for _, t in data])
    seen = np.take_along_axis(tags, ix, axis=1).ravel()
    return (0.5 + np.bincount(seen, weights=y.ravel(), minlength=4)) / (
        1 + np.bincount(seen, minlength=4)
    )


def raw(data):
    return np.stack([f.infer(fields)[0].mean(0) for fields, _ in data])


def prior(a):
    return np.column_stack([np.ones(len(a)), a / a.sum(1, keepdims=True)])


def fixed(data, z, rates):
    tags = np.stack([t for _, t in data])
    return {
        k: d.norm(z * prior(r[tags])[:, :, None])
        for k, r in {"flat": np.ones(4), "learn": rates, "known": RISK}.items()
    }


def grade(probs, meta):
    loc, label = map(np.stack, zip(*meta, strict=True))
    used = np.zeros((len(loc), 8), bool)
    common = d.next_index(probs["flat"], "pair", used)
    out = {}
    for k, p in probs.items():
        start = d.decide(p.sum(1))
        top = p.sum(2).round(12).argmax(1)
        find = d.next_index(p, "find", used)
        pair = d.next_index(p, "pair", used)

        def after(ix, p=p, start=start):
            return d.grade(d.update(p, ix, ix == loc), start, label).sum(0)

        pre = d.grade(p, start, label).sum(0)
        diff = d.grade(p, d.decide(probs["flat"].sum(1)), label).sum(0)
        out[k] = np.r_[
            (loc > 0).sum(),
            (find == loc).sum(),
            ((top == loc) & (top > 0)).sum(),
            ((top != loc) & (top > 0)).sum(),
            pre[:2],
            after(find),
            after(pair),
            after(common),
            diff[2:],
        ].tolist()
    return out


def trial(seed):
    rng = np.random.default_rng(seed)
    rates = histogram(*training(rng, 1024))

    def evaluate(e):
        data, meta = zip(*(generate(rng, e) for _ in range(128)), strict=True)
        return grade(fixed(data, raw(data), rates), meta)

    return {"seed": seed, "rates": rates.tolist(), "env": [evaluate(e) for e in ENV]}


def study(seeds=SEEDS):
    return [trial(i) for i in seeds]


if __name__ == "__main__":
    print(json.dumps(study(), sort_keys=True, allow_nan=False))
