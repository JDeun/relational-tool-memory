"""Factor sign transport into one belief over partitions and six lag weights."""

import json

import numpy as np
import torch
from rtm_repair_memodaydory_maplearchswift import (
    GROUP,
    a,
    answers,
    classify,
    d,
    damage,
    h,
    initial,
    m,
    moments,
    prepare,
    q,
    read,
    samples,
    score,
    transfer,
    transition,
    variant,
    votes,
    x,
)

SEEDS = range(304701001, 304701009)


def loss_at(data, w, tag):
    p, e, _, obs, masks, tabs, _, _, target = data
    n = len(p)
    belief = p.new_full((n, 6), 1 / 6)
    strength = 0.8 * w[0].sigmoid()
    fade = 0.5 * w[1].sigmoid()
    pre, rates = p, torch.ones_like(belief)
    scores = []
    for t in range(20):
        val = obs[:, t]
        raw = p * val
        post = raw / raw.sum((1, 2, 3), keepdim=True)
        scores.append(
            (answers(post, masks[:, t], tabs[:, t]) - target[:, t])
            .square()
            .sum(1)
            .mean()
        )
        if t:
            even = (pre * val).sum((1, 2, 3))
            odd = (pre.flip(-1) * val).sum((1, 2, 3))
            like = (even + odd)[:, None] + rates * (even - odd)[:, None]
            z = like if tag == "local" else belief * like
            belief = (1 - fade) * z / z.sum(1, keepdim=True) + fade / 6
        signs = e[:, t + 2 : t + 5, 40].flip(-1)
        rates = 0.16 + strength * torch.cat((signs, -signs), 1)
        rho = (belief * rates).sum(1)[:, None, None, None]
        pre = 0.9 * post + 0.05 * (post[:, :, GROUP[1]] + post[:, :, GROUP[2]])
        p = ((1 + rho) * pre + (1 - rho) * pre.flip(-1)) / 2
    return torch.stack(scores).mean()


@torch.enable_grad()
def train(first, coef, n=8):
    data = samples(first, coef, n)
    models = {}
    curves = {}
    for key in ("memory", "local"):
        z = torch.zeros(2, dtype=torch.float64, requires_grad=True)
        opt = torch.optim.Adam([z], lr=0.1)
        curves[key] = []
        for _ in range(8):
            opt.zero_grad()
            loss = loss_at(data, z, key)
            curves[key].append(loss.item())
            loss.backward()
            opt.step()
        models[key] = z.detach().numpy().copy()
    return models, curves


def rates(w):
    return np.array([0.8, 0.5]) / (1 + np.exp(-w))


class Memory:
    def __init__(self, p, ar, models, tag):
        self.pre = moments(p)
        self.tag = tag
        w = models.get(tag, models["memory"])
        if tag == "default":
            w = np.zeros(2)
        self.scale, self.fade = rates(w)
        self.b = np.full(6, 1 / 6)
        self.last = [2 * int(t[2]) - 1 for t in ar[-2:]]
        self.rates = np.ones(6)

    def prior(self, base=False):
        v = self.pre.copy()
        rho = self.b @ self.rates
        if len(self.last) == 3:
            if self.tag == "negative":
                rho = 0.32 - rho
            if self.tag == "fixed" or (base and self.tag == "readout"):
                rho = 0.16
        v[1:3] *= rho
        return v

    def see(self, row, mask, pack):
        y, z, _, _ = transition(self.prior(True), row, mask, pack, 1.0)
        if self.tag == "readout":
            y = transition(self.prior(), row, mask, pack)[0]
        if len(self.last) == 3:
            a, b, d, _ = self.pre
            e, f = row[3].T
            common = (e + f) @ a
            delta = (e - f) @ np.where(mask, d, b)
            like = common + delta * self.rates
            u = like if self.tag == "local" else like * self.b
            self.b = (1 - self.fade) * u / u.sum() + self.fade / 6
        self.pre = z
        self.last = self.last[-2:] + [2 * int(row[6]) - 1]
        g = np.asarray(self.last[::-1])
        self.rates = 0.16 + self.scale * np.r_[g, -g]
        return y

    def snap(self, y):
        return np.r_[
            self.pre.ravel(), self.b, self.last, self.rates
        ].tobytes(), y.tobytes()


class Enumerate:
    def __init__(self, p, ar, models):
        self.all = np.stack([p] * 6)
        self.w = np.full(6, 1 / 6)
        self.scale, self.fade = rates(models["memory"])
        self.signs = [2 * int(u[2]) - 1 for u in ar]

    def prior(self):
        return np.einsum("k,khgm->hgm", self.w, self.all)

    def see(self, row, mask, pack):
        joint = self.all * d.like(row, mask)[None]
        raw = np.einsum("k,khgm->hgm", self.w, joint)
        post = raw / raw.sum()
        y = read(post, mask, pack)
        self.w = self.w * joint.sum((1, 2, 3))
        self.w = (1 - self.fade) * self.w / self.w.sum() + self.fade / 6
        self.signs.append(2 * int(row[6]) - 1)
        pre = 0.9 * post + 0.05 * (post[:, GROUP[1]] + post[:, GROUP[2]])
        flip = np.array(
            [
                0.42 - 0.5 * self.scale * sg * self.signs[-1 - j]
                for sg in (1, -1)
                for j in range(3)
            ]
        )[:, None, None, None]
        self.all = (1 - flip) * pre + flip * pre[..., ::-1]
        return y


def replay(ar, coef, models, certain, entries):
    b = Memory(initial(ar, coef, certain), ar, models, "memory")
    return [b.snap(b.see(*e[:3])) for e in entries]


def run(seed, k, kind, interrupt, coef, flips, models):
    events = h.release(seed, k, kind, interrupt, x.truth(seed, k), seed)
    ar, logs = transfer(events, k % 2, flips)
    start = initial(ar, coef)
    bank = {
        t: Memory(start, ar, models, t)
        for t in ("memory", "local", "fixed", "negative", "default", "readout")
    }
    ref = Enumerate(start, ar, models)
    b = bank["memory"]
    entries = []
    error = 0.0
    for event in events:
        pre = prepare(event, x.law(k % 2))
        masks = q.bits(event)
        p, _ = votes(bank["fixed"].prior(), masks, pre)
        i = q.rank(p.max(2).sum(1))
        row, known = q.tools.observe(event, pre, i)
        mask = masks[i]
        pack = q.v.packet(row, known, pre[2])
        pred = {tag: g.see(row, mask, pack) for tag, g in bank.items()}
        direct = ref.see(row, mask, pack)
        y = pred["memory"]
        error = max(
            error,
            float(abs(direct - y).max()),
            float(abs(b.prior() - moments(ref.prior())).max()),
            float(abs(b.b - ref.w).max()),
        )
        assert q.rank(y) == q.rank(direct) and error < 1e-10
        pred["direct"] = direct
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
        lagged=True,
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
