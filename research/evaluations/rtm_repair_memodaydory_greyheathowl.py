"""Learn a relation transition, then weight it by subsequent public evidence."""

import json

import numpy as np
import torch
from rtm_repair_memodaydory_ashmerepipit import (
    BASE,
    Filter,
    Fixed,
    Gate,
    a,
    classify,
    d,
    damage,
    h,
    m,
    move,
    q,
    read,
    score,
    train,
    transfer,
    variant,
    x,
)
from rtm_repair_memodaydory_blueheathfinch import moments
from rtm_repair_memodaydory_pineheronchat import prepare, votes
from rtm_repair_memodaydory_snowybrookjay import features, independent, layer, prefix

SEEDS = range(302901001, 302901009)


def weight(r):
    return 1 / (1 + 3 * np.exp(-r))


def adjust(r, f, g, obs):
    return 0.8 * r + np.log((g * obs).sum() / (f * obs).sum())


def matrix(post):
    p, q, r = 0.9, 0.05, 0.05
    g = sum(np.eye(10)[idx] * v for idx, v in zip(m.GROUP[:3], (p, q, r), strict=True))
    return np.einsum("hgm,gk,mj->hkj", post, g, [[0.58, 0.42], [0.42, 0.58]])


class Race:
    def __init__(self, ar, coef, models, certain=False, external=False, constant=False):
        self.f = self.g = Filter(ar, coef, "once", certain, False).prior()
        self.w = models["memory"]
        self.params = [torch.from_numpy(x) for x in self.w]
        self.hidden = np.zeros(16)
        self.r = 0.0
        self.external = external
        self.constant = constant
        for e, u in prefix(ar):
            self.step(e, u, self.f, None)

    def prior(self):
        w = weight(self.r)
        return (1 - w) * self.f + w * self.g

    def step(self, e, u, post, delta):
        if self.external:
            if delta is not None:
                u = u + 4 * np.einsum("hgm,h,m->g", delta, [1.0, -1.0], [1.0, -1.0])
            self.hidden, g = independent(self.hidden, e, u, self.w, post)
            if delta is not None:
                self.f, self.g = matrix(post), g
        else:
            h, z = layer(
                torch.from_numpy(self.hidden),
                torch.from_numpy(e),
                torch.from_numpy(u),
                self.params,
                "memory",
                None if delta is None else torch.from_numpy(delta),
            )
            self.hidden = h.numpy()
            if delta is not None:
                v = torch.from_numpy(post)
                self.f = move(v, torch.from_numpy(BASE)).numpy()
                self.g = move(v, z).numpy()

    def see(self, row, mask, pack):
        p = self.prior()
        obs = d.like(row, mask)
        raw = p * obs
        post = raw / raw.sum()
        y = read(post, mask, pack)
        if not self.constant:
            self.r = adjust(self.r, self.f, self.g, obs)
        self.step(*features(obs, row[6], False), post, post - p)
        return y

    def array(self):
        return np.r_[self.f.ravel(), self.g.ravel(), self.hidden, self.r]

    def snap(self, y):
        return self.array().tobytes(), y.tobytes()


def replay(ar, coef, models, certain, entries):
    b = Race(ar, coef, models, certain)
    return [b.snap(b.see(*e[:3])) for e in entries]


def run(seed, k, kind, interrupt, coef, flips, models):
    events = h.release(seed, k, kind, interrupt, x.truth(seed, k), seed)
    ar, logs = transfer(events, k % 2, flips)
    b = Race(ar, coef, models)
    direct = Race(ar, coef, models, external=True)
    const = Race(ar, coef, models, constant=True)
    fixed = Fixed(ar, coef)
    net = Gate(ar, coef, models, "memory")
    extra = [
        Gate(ar, coef, models, tag)
        for tag in ("zero", "negative", "ablated", "local", "readout")
    ]
    r = 0.0
    entries = []
    weights = []
    error = 0.0
    for event in events:
        pre = prepare(event, x.law(k % 2))
        masks = q.bits(event)
        p, _ = votes(moments(b.prior()), masks, pre)
        i = q.rank(p.max(2).sum(1))
        alt, _ = votes(moments(direct.prior()), masks, pre)
        assert i == q.rank(alt.max(2).sum(1))
        row, known = q.tools.observe(event, pre, i)
        mask = masks[i]
        pack = q.v.packet(row, known, pre[2])
        weights.append(weight(b.r))
        y = b.see(row, mask, pack)
        z = direct.see(row, mask, pack)
        error = max(
            error, float(abs(y - z).max()), float(abs(b.array() - direct.array()).max())
        )
        assert q.rank(y) == q.rank(z) and error < 1e-10
        obs = d.like(row, mask)
        split = ((1 - weight(r)) * fixed.p + weight(r) * net.prior) * obs
        r = adjust(r, fixed.p, net.prior, obs)
        pred = {
            "memory": y,
            "direct": z,
            "quarter": const.see(row, mask, pack),
            "split": read(split / split.sum(), mask, pack),
            "fixed": fixed.step(row, mask, pack),
            "neural": net.predict(row, mask, pack)[0]["memory"],
        }
        for v in extra:
            pred.update(v.predict(row, mask, pack)[0])
        entries.append((row, mask, pack, pred, b.snap(y)))
    out, _ = score([(logs, entries)], {k: (0, k) for k in entries[0][3]})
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
        weights_used=weights,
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
        "weights": {k: [z.tolist() for z in w] for k, w in models.items()},
    }


if __name__ == "__main__":
    print(json.dumps(study(SEEDS), sort_keys=True, allow_nan=False))
