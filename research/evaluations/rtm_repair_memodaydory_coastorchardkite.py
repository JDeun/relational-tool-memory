"""Project cause and state conditionally, with a fully expanded reference."""

import json

import numpy as np
from rtm_repair_memodaydory_willowcoastrobin import (
    GROUP,
    MASS,
    SIDES,
    Mix,
    a,
    classify,
    d,
    damage,
    evaluate,
    groups,
    initial,
    m,
    moments,
    params,
    prepare,
    q,
    read,
    release,
    schedule,
    score,
    train,
    transfer,
    transition,
    variant,
    votes,
    x,
)

SEEDS = range(306701001, 306701009)


class Compact:
    def __init__(self, p, ar, w):
        self.pre = p
        self.w = np.tile(MASS[:, None], (1, 2))
        self.last = [2 * int(row[2]) - 1 for row in ar[-2:]]
        self.scale, self.lag, self.fade = params(w)

    def rates(self):
        if len(self.last) < 3:
            return np.ones((9, 2))
        s = np.array(self.last[::-1])
        return 0.16 + np.vstack(
            [
                self.scale * SIDES[:, None] * [1.0, -1.0],
                np.repeat(self.lag * np.r_[s, -s][:, None], 2, 1),
            ]
        )

    def see(self, row, mask, pack):
        obs = d.like(row, mask)
        f = (1 - self.rates()) / 2
        avg = (self.w * f).sum(0)[:, None, None]
        direct = self.pre * obs
        reverse = self.pre[..., ::-1] * obs
        z = (1 - avg) * direct + avg * reverse
        self.evidence = z.sum()
        assert self.evidence > 0.0
        post = z / self.evidence
        y = read(post, mask, pack)
        mass = self.w * ((1 - f) * direct.sum((1, 2)) + f * reverse.sum((1, 2)))
        self.belief = groups(mass.sum(1) / self.evidence)
        denom = mass.sum(0)
        w = np.divide(mass, denom, out=np.tile(MASS[:, None], (1, 2)), where=denom > 0)
        self.w = (1 - self.fade) * w + self.fade * MASS[:, None]
        self.pre = 0.9 * post + 0.05 * (post[:, GROUP[1]] + post[:, GROUP[2]])
        self.last = self.last[-2:] + [2 * int(row[6]) - 1]
        return y

    def snap(self, y):
        return (
            self.pre.tobytes(),
            y.tobytes(),
            tuple(self.last),
            self.w.tobytes(),
            self.belief.tobytes(),
        )


class Exact:
    def __init__(self, p, ar, w):
        self.p = MASS[:, None, None, None] * p
        self.scale, self.lag, self.fade = params(w)
        self.history = [2 * int(t[2]) - 1 for t in ar]

    def see(self, row, mask, pack):
        z = self.p * d.like(row, mask)[None]
        z /= z.sum()
        y = read(z.sum(0), mask, pack)
        self.belief = groups(z.sum((1, 2, 3)))
        joint = z.sum((2, 3))
        norm = joint.sum(0)
        weighted = np.where(
            norm > 0, joint / np.where(norm > 0, norm, 1), MASS[:, None]
        )
        z = weighted[:, :, None, None] * z.sum(0)[None]
        step = np.eye(9) * (1 - self.fade) + self.fade * MASS[:, None]
        u = np.einsum("ij,jhgm->ihgm", step, z)
        v = 0.9 * u + 0.05 * (u[:, :, GROUP[1]] + u[:, :, GROUP[2]])
        self.history.append(2 * int(row[6]) - 1)
        f = np.array(
            [[0.42 - 0.5 * self.scale * s, 0.42 + 0.5 * self.scale * s] for s in SIDES]
            + [
                [0.42 - 0.5 * self.lag * i * self.history[-1 - j]] * 2
                for i in (1, -1)
                for j in range(3)
            ]
        )[:, :, None, None]
        self.p = (1 - f) * v + f * v[..., ::-1]
        return y


def replay(ar, coef, models, certain, entries):
    b = Compact(initial(ar, coef, certain), ar, models["memory"])
    return [b.snap(b.see(*e[:3])) for e in entries]


def run(seed, k, kind, interrupt, coef, flips, models, assign=schedule):
    pattern = assign(seed, k)
    events = release(seed, k, kind, interrupt, x.truth(seed, k), seed, pattern)
    ar, logs = transfer(events, k % 2, flips)
    p = initial(ar, coef)
    bank = {
        tag: Mix(p, ar, models["memory"], tag)
        for tag in ("memory", "erase", "reset", "readout")
    }
    bank["joint"] = bank["memory"]
    bank["memory"] = Compact(p, ar, models["memory"])
    full = []
    b = bank["memory"]
    fixed = moments(p)
    ref = Exact(p, ar, models["memory"])
    entries = []
    prob = []
    error = nll = 0.0
    for event in events:
        pre = prepare(event, x.law(k % 2))
        masks = q.bits(event)
        pred, _ = votes(fixed, masks, pre)
        i = q.rank(pred.max(2).sum(1))
        row, known = q.tools.observe(event, pre, i)
        mask = masks[i]
        pack = q.v.packet(row, known, pre[2])
        pred = {tag: g.see(row, mask, pack) for tag, g in bank.items()}
        pred["fixed"], fixed, _, _ = transition(fixed, row, mask, pack)
        pred["direct"] = ref.see(row, mask, pack)
        y = pred["memory"]
        f = (1 - b.rates())[:, :, None, None] / 2
        complete = b.w[:, :, None, None] * ((1 - f) * b.pre + f * b.pre[..., ::-1])
        full.append(bank["joint"].belief)
        error = max(
            error,
            float(abs(pred["direct"] - y).max()),
            float(abs(complete - ref.p).max()),
            float(abs(b.belief - ref.belief).max()),
        )
        assert q.rank(y) == q.rank(pred["direct"]) and error < 1e-10
        prob.append(b.belief)
        nll -= float(np.log(b.evidence))
        entries.append((row, mask, pack, pred, b.snap(y)))
    out, _rows = score([(logs, entries)], {k: (0, k) for k in entries[0][3]})
    labels = pattern[3:23]
    clean = [(u, y ^ int(f), b) for (u, y, b), f in zip(ar, flips, strict=True)]
    before = [e[4] for e in entries]
    good = replay(clean, coef, models, True, entries)
    assert before == replay(ar, coef, models, False, entries) and good == replay(
        clean, coef, models, True, entries
    )
    changes = sum(
        q.rank(np.frombuffer(u[1])) != q.rank(np.frombuffer(v[1]))
        for u, v in zip(before, good, strict=True)
    )
    out.update(
        kind=kind,
        interrupt=interrupt,
        corrupt=any(flips),
        damage=classify(flips),
        error=error,
        revised=changes,
        mixed=evaluate(prob, labels),
        full=evaluate(full, labels),
        cause=int(labels[0]),
        nll=nll,
    )
    return out


def study(seeds):
    first = seeds[0]
    fit = m.fit(first + 50000)
    models, curves = train(first + 60000, fit[1])
    batches = [
        [
            run(
                first + i,
                k,
                q.u.KINDS[(i + k) % 4],
                (i + k) % 8 >= 4,
                fit[1],
                damage(first + i, k, variant(first, k, i)),
                models,
            )
            for k in range(8)
        ]
        for i in range(8)
    ]
    return {
        "version": a.version(),
        "batches": batches,
        "fit": [v.tolist() for v in fit],
        "curves": curves,
        "weights": {k: w.tolist() for k, w in models.items()},
    }


if __name__ == "__main__":
    print(json.dumps(study(SEEDS), sort_keys=True, allow_nan=False))
