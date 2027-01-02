"""A single leaky memory of interpretation belief changes sign transport."""

import json

import numpy as np
import torch
from rtm_repair_memodaydory_ashmerepipit import (
    BASE,
    Filter,
    a,
    classify,
    d,
    damage,
    h,
    m,
    move,
    q,
    read,
    samples,
    score,
    transfer,
    variant,
    x,
)
from rtm_repair_memodaydory_blueheathfinch import moments, transition
from rtm_repair_memodaydory_pineheronchat import prepare, votes
from rtm_repair_memodaydory_snowybrookjay import answers

SEEDS = range(303101001, 303101009)


def train_loss(data, params):
    p, _, _, obs, masks, tabs, _, _, target = data
    hidden = (p[:, 0] - p[:, 1]).sum((1, 2))
    losses = []
    for t in range(20):
        raw = p * obs[:, t]
        post = raw / raw.sum((1, 2, 3), keepdim=True)
        y = answers(post, masks[:, t], tabs[:, t])
        losses.append((y - target[:, t]).square().sum(1).mean())
        c = (post[:, 0] - post[:, 1]).sum((1, 2))
        hidden = 0.8 * hidden + 0.2 * c
        features = torch.stack([torch.ones_like(c), c, hidden, c - hidden], 1)
        logit = torch.from_numpy(BASE).repeat(len(c), 1)
        logit[:, 3] += features @ params
        p = move(post, logit)
    return torch.stack(losses).mean()


@torch.enable_grad()
def train(first, coef, n=8):
    data = samples(first, coef, n)
    models = {}
    curves = {}
    for key, count in (("memory", 4), ("current", 2), ("constant", 1)):
        mask = (torch.arange(4) < count).double()
        z = torch.zeros(4, dtype=torch.float64, requires_grad=True)
        optimizer = torch.optim.Adam([z], lr=0.03)
        curves[key] = []
        for _ in range(8):
            optimizer.zero_grad()
            loss = train_loss(data, z * mask)
            curves[key].append(loss.item())
            loss.backward()
            optimizer.step()
        models[key] = (z * mask).detach().numpy()
    return models, curves


def logit(params, c, h):
    return BASE[3] + np.array([1.0, c, h, c - h]) @ params


class State:
    def __init__(self, p, params, tag):
        self.p = self.view = p
        self.params = params
        self.h = (p[0] - p[1]).sum()
        self.tag = tag

    def see(self, row, mask, pack):
        obs = d.like(row, mask)
        raw = self.p * obs
        post = raw / raw.sum()
        z = self.view * obs
        y = read(z / z.sum(), mask, pack)
        c = (post[0] - post[1]).sum()
        self.h = 0.8 * self.h + 0.2 * c
        g = BASE.copy()
        g[3] = logit(self.params, c, -self.h if self.tag == "negative" else self.h)
        self.view = move(torch.from_numpy(post), torch.from_numpy(g)).numpy()
        self.p = (
            move(torch.from_numpy(post), torch.from_numpy(BASE)).numpy()
            if self.tag == "readout"
            else self.view
        )
        return y

    def snap(self, y):
        return (self.p.tobytes(), self.h.tobytes(), y.tobytes())


def initial(ar, coef, certain=False):
    return Filter(ar, coef, "once", certain, False).prior()


def replay(ar, coef, models, certain, entries):
    b = State(initial(ar, coef, certain), models["memory"], "memory")
    return [b.snap(b.see(*e[:3])) for e in entries]


def collect(seed, k, kind, interrupt, coef, flips, models, primary):
    events = h.release(seed, k, kind, interrupt, x.truth(seed, k), seed)
    ar, logs = transfer(events, k % 2, flips)
    p = initial(ar, coef)
    bank = {
        j: State(p, models.get(j, models["memory"]), j)
        for j in ("memory", "current", "constant", "negative", "readout")
    }
    bank["fixed"] = State(p, np.zeros(4), "fixed")
    ref = moments(p)
    trace = ref[3].sum()
    entries = []
    error = 0.0
    for event in events:
        pre = prepare(event, x.law(k % 2))
        masks = q.bits(event)
        g = moments(bank["memory" if primary else "fixed"].p)
        probs, _ = votes(g, masks, pre)
        i = q.rank(probs.max(2).sum(1))
        if primary:
            alt, _ = votes(ref, masks, pre)
            assert i == q.rank(alt.max(2).sum(1))
        row, known = q.tools.observe(event, pre, i)
        mask = masks[i]
        pack = q.v.packet(row, known, pre[2])
        pred = {j: b.see(row, mask, pack) for j, b in bank.items()}
        direct, ref, _, _ = transition(ref, row, mask, pack, 1.0)
        c = ref[3].sum()
        trace = 0.8 * trace + 0.2 * c
        u, v, w, z = models["memory"]
        r = BASE[3] + u + (v + z) * c + (w - z) * trace
        ref[1:3] *= -np.tanh(r / 2)
        b = bank["memory"]
        y = pred["memory"]
        error = max(
            error,
            float(abs(direct - y).max()),
            float(abs(ref - moments(b.p)).max()),
            float(abs(trace - b.h)),
        )
        assert q.rank(y) == q.rank(direct) and error < 1e-10
        pred["direct"] = direct
        entries.append((row, mask, pack, pred, b.snap(y)))
    return ar, logs, entries, error


def run(seed, k, kind, interrupt, coef, flips, models):
    paths = [
        collect(seed, k, kind, interrupt, coef, flips, models, j) for j in (True, False)
    ]
    routes = {key: (0, key) for key in paths[0][2][0][3] if key != "fixed"}
    routes.update(mf=(0, "fixed"), fm=(1, "memory"), fixed=(1, "fixed"))
    out, _ = score([(b[1], b[2]) for b in paths], routes)
    changes = []
    for ar, _, entries, _ in paths:
        clean = [(u, y ^ int(f), b) for (u, y, b), f in zip(ar, flips, strict=True)]
        before = [e[4] for e in entries]
        good = replay(clean, coef, models, True, entries)
        assert before == replay(ar, coef, models, False, entries) and good == replay(
            clean, coef, models, True, entries
        )
        changes.append(
            sum(
                q.rank(np.frombuffer(u[2])) != q.rank(np.frombuffer(v[2]))
                for u, v in zip(before, good, strict=True)
            )
        )
    out.update(
        kind=kind,
        interrupt=interrupt,
        corrupt=any(flips),
        damage=classify(flips),
        error=max(p[3] for p in paths),
        revised=changes[0],
        other=changes[1],
        single=True,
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
