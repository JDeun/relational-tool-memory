"""Condition sign transport on interpretation; verify by enumerating both signs."""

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
    q,
    read,
    samples,
    score,
    transfer,
    variant,
    x,
)
from rtm_repair_memodaydory_blueheathfinch import (
    GROUP,
    compress,
    expand,
    moments,
    transition,
)
from rtm_repair_memodaydory_pineheronchat import prepare, votes
from rtm_repair_memodaydory_snowybrookjay import answers

SEEDS = range(303301001, 303301009)


def transport(post, params):
    g = BASE[3] + params[0] + params[1] * post.new_tensor([1.0, -1.0])
    f = g.sigmoid()[:, None, None]
    v = 0.9 * post + 0.05 * (post[..., GROUP[1], :] + post[..., GROUP[2], :])
    return (1 - f) * v + f * v.flip(-1)


def train_loss(data, params):
    p, _, _, obs, masks, tabs, _, _, target = data
    losses = []
    for t in range(20):
        raw = p * obs[:, t]
        post = raw / raw.sum((1, 2, 3), keepdim=True)
        y = answers(post, masks[:, t], tabs[:, t])
        losses.append((y - target[:, t]).square().sum(1).mean())
        p = transport(post, params)
    return torch.stack(losses).mean()


@torch.enable_grad()
def train(first, coef, n=8):
    data = samples(first, coef, n)
    models = {}
    curves = {}
    for key, count in (("memory", 2), ("constant", 1)):
        mask = (torch.arange(2) < count).double()
        z = torch.zeros(2, dtype=torch.float64, requires_grad=True)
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


def coupling(params):
    p, n = -np.tanh((BASE[3] + params[0] + params[1] * np.array([1.0, -1.0])) / 2)
    return np.array([[p + n, p - n], [p - n, p + n]]) * 0.5


class Link:
    def __init__(self, p, params, tag):
        self.n = 31 if tag == "small" else 40
        self.state = self.view = compress(moments(p), self.n)
        self.mat = coupling(params * np.array([1.0, -1.0]) if tag == "swap" else params)
        self.tag = tag

    def see(self, row, mask, pack):
        y, z, _, _ = transition(expand(self.state), row, mask, pack, 1.0)
        if self.tag == "readout":
            y = transition(expand(self.view), row, mask, pack)[0]
            base = z.copy()
            base[1:3] *= 0.16
            self.state = compress(base, self.n)
        z[1:3] = self.mat @ z[1:3]
        self.view = compress(z, self.n)
        if self.tag != "readout":
            self.state = self.view
        return y

    def snap(self, y):
        return (self.state.tobytes(), self.mat.tobytes(), y.tobytes())


def initial(ar, coef, certain=False):
    return Filter(ar, coef, "once", certain, False).prior()


def replay(ar, coef, models, certain, entries):
    b = Link(initial(ar, coef, certain), models["memory"], "memory")
    return [b.snap(b.see(*e[:3])) for e in entries]


def collect(seed, k, kind, interrupt, coef, flips, models, primary):
    events = h.release(seed, k, kind, interrupt, x.truth(seed, k), seed)
    ar, logs = transfer(events, k % 2, flips)
    ref = initial(ar, coef)
    bank = {
        j: Link(ref, models.get(j, models["memory"]), j)
        for j in ("memory", "constant", "swap", "readout", "small")
    }
    bank["fixed"] = Link(ref, np.zeros(2), "fixed")
    entries = []
    error = 0.0
    for event in events:
        pre = prepare(event, x.law(k % 2))
        masks = q.bits(event)
        g = expand(bank["memory" if primary else "fixed"].state)
        probs, _ = votes(g, masks, pre)
        i = q.rank(probs.max(2).sum(1))
        if primary:
            alt, _ = votes(moments(ref), masks, pre)
            assert i == q.rank(alt.max(2).sum(1))
        row, known = q.tools.observe(event, pre, i)
        mask = masks[i]
        pack = q.v.packet(row, known, pre[2])
        pred = {j: b.see(row, mask, pack) for j, b in bank.items()}
        raw = ref * d.like(row, mask)
        post = raw / raw.sum()
        direct = read(post, mask, pack)
        ref = transport(
            torch.from_numpy(post), torch.from_numpy(models["memory"])
        ).numpy()
        b = bank["memory"]
        y = pred["memory"]
        error = max(
            error,
            float(abs(direct - y).max()),
            float(abs(expand(b.state) - moments(ref)).max()),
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
