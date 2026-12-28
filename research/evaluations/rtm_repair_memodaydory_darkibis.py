"""A common clock across policies when calibration sensors themselves can fail."""

import json

import numpy as np
import rtm_repair_memodaydory_surfprion as a

l = a.l
k, f, h, p = l.k, l.f, l.h, l.p
d = l.d
SEEDS = range(92501001, 92501049)
RATE = np.array(
    [
        [[0.87, 0.25], [0.31, 0.83], [0.58, 0.47]],
        [[0.46, 0.17], [0.21, 0.51], [0.32, 0.24]],
    ]
)


def train(rng):
    rates = (1 + (rng.random((128, 2, 3, 2)) < RATE).sum(0)) / 130

    def freq(v):
        return (1 + (rng.random(1536) < v).sum()) / 1538

    return d.model(
        rates, 1 - 2 * freq(0.26), 1 - 2 * freq(0.16), freq(0.28), freq(0.20)
    )


def strongest(q):
    return int(np.argmax(abs(q[0, :, 2] - q[0, :, 1])))


def law(mode):
    if mode in (2, 5):
        return np.full_like(RATE, 0.38 if mode == 2 else 0.62)
    if mode in (1, 4, 7):
        return RATE[:, :, ::-1]
    return RATE


def stream(rng, mode, j):
    r = law(mode).reshape(6, 2).copy()
    if mode in (3, 4):
        r[j] = r[j, ::-1].copy()
    both = rng.random((24, 6, 2)) < r
    shared = rng.random(24)
    if mode in (6, 7):
        both[(shared < 0.4) & (np.arange(24) >= 5)] = False
    return 2 * both[:, :, 0].astype(int) + both[:, :, 1]


class Clock:
    def __init__(self, data):
        self.data = data
        self.used = np.zeros(6, int)

    def __getitem__(self, idx):
        n, j = idx
        assert n == self.used[j]
        t = self.used.sum()
        self.used[j] += 1
        return self.data[t, j]


def plans(sys, bank):
    results = {}
    for name in ("cycle", "decision", "info"):
        seq = l.path(sys, Clock(bank), name)
        results[name] = seq[10]
        if name == "cycle":
            results["cycle_full"] = seq[23]
    results["decision_bound"] = a.contrast(sys, Clock(bank), True)
    return results


def assess(rng, m, models, systems, mode, planner):
    bank = stream(rng, mode, strongest(systems[""][2]))
    methods = {
        prefix + key: choice
        for prefix, sys in systems.items()
        for key, choice in planner(sys, bank).items()
    }
    v, _ = f.draw(rng, 256, np.zeros(4))
    r = law(mode)[v.fault, v.kind]
    v = v._replace(drive=(*v.drive[:4], r, v.drive[-1]))
    rec = f.log(v)
    obs, prob = l.b.e.evaluate(models, d.posterior(m, rec.hist), rec)
    scores = {name: l.b.e.average(w, obs, prob) for name, (_, w, _) in methods.items()}
    return {
        "scores": h.grade(v, scores, "cycle_full"),
        "stats": {name: [n] for name, (n, _, _) in methods.items()},
    }


def trial(seed, planner=plans):
    rng = np.random.default_rng(seed)
    m = train(rng)
    models = k.anchors(m)
    tab = k.table(models, k.design(rng, m))
    sys = {
        "": a.balance(l.system(m, tab, False)),
        "fixed_": a.balance(l.system(m, tab, True)),
    }
    return [assess(rng, m, models, sys, j, planner) for j in range(8)]


def report(rows, seeds):
    ix = np.random.default_rng(seeds[0] + 40000).integers(
        len(seeds), size=(20000, len(seeds))
    )
    groups = {str(j): [i for i in range(8) if i != j] for j in range(8)}
    groups.update(
        all=range(8),
        known=range(6),
        flat=(2, 5),
        fault=(3, 4),
        block=(6, 7),
        normal=(0, 1),
    )
    tests = {
        ref: {key: l.test.test(rows, ix, g, ref) for key, g in groups.items()}
        for ref in ("cycle_full", "fixed_cycle_full")
    }
    return {"tests": tests, "rows": rows}


def study(seeds=SEEDS):
    return report([trial(v) for v in seeds], seeds)


if __name__ == "__main__":
    print(json.dumps(study(), sort_keys=True, allow_nan=False))
