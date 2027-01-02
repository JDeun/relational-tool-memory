"""Cross independent tool choices with two readers on the same observations."""

import json

import numpy as np
import torch
from rtm_repair_memodaydory_mapleportdove import Packed, fold
from rtm_repair_memodaydory_snowybrookjay import (
    BASE,
    SHAPES,
    Filter,
    Gate,
    a,
    classify,
    d,
    damage,
    h,
    loss_at,
    m,
    move,
    own,
    q,
    read,
    samples,
    transfer,
    variant,
    x,
)

SEEDS = range(300101001, 300101009)
ORDER = ("memory", "mf", "fm", "fixed")


def score(paths, routes):
    own.grade([logs + [(r[0], r[3]) for r in entries] for logs, entries in paths])
    frames = zip(*(entries for _, entries in paths), strict=True)
    rows = [
        q.v.c.record([(r[0], r[3]) for r in rs], routes, False, i)
        for i, rs in enumerate(frames)
    ]
    return q.a.summary(rows, tuple(routes)), rows


def code(hits):
    return sum(int(all(hits[k])) << j for j, k in enumerate(ORDER))


class Fixed:
    def __init__(self, archive, coef, certain=False):
        self.p = Filter(archive, coef, "once", certain, False).prior()

    def step(self, row, mask, pack):
        z = self.p * d.like(row, mask)
        z /= z.sum()
        ans = read(z, mask, pack)
        self.p = move(torch.from_numpy(z), torch.from_numpy(BASE)).numpy()
        return ans


def collect(seed, k, kind, interrupt, coef, flips, models, compact, main):
    events = h.release(seed, k, kind, interrupt, x.truth(seed, k), seed)
    archive, logs = transfer(events, k % 2, flips)
    p = Packed(archive, coef, models, compact)
    fixed = Fixed(archive, coef)
    entries = []
    if main:
        gates = [
            Gate(archive, coef, models, tag)
            for tag in ("zero", "negative", "ablated", "local", "readout")
        ]
        bank = {t: Filter(archive, coef, t, verify=False) for t in ("once", "discard")}
    for event in events:
        g = p.cp if main else fixed.p
        pre = q.tools.prepare(event, x.law(k % 2), g.sum(0))
        masks = q.bits(event)
        v = x.forecast(g, masks, pre[2], pre[4])
        i = x.select(v)
        if main:
            for z in (p.prior, p.direct):
                alt = x.forecast(z, masks, pre[2], pre[4])
                p.check(v, alt)
                assert i == x.select(alt)
        row, known = q.tools.observe(event, pre, i)
        mask = masks[i]
        pack = q.v.packet(row, known, pre[2])
        pred, snap = p.predict(row, mask, pack)
        y = fixed.step(row, mask, pack)
        pred["mf" if main else "fixed"] = y
        if main:
            for b in gates:
                pred.update(b.predict(row, mask, pack)[0])
            for tag, b in bank.items():
                pred[tag] = read(b.advance([d.like(row, mask)], row[6]), mask, pack)
        entries.append((row, mask, pack, pred, (snap, fixed.p.tobytes(), y.tobytes())))
    return archive, logs, entries, p.err


def verify(archive, coef, flips, models, compact, entries):
    clean = [(t, y ^ int(b), s) for (t, y, s), b in zip(archive, flips, strict=True)]

    def replay(ar, certain):
        p = Packed(ar, coef, models, compact, certain)
        f = Fixed(ar, coef, certain)
        out = []
        for v in entries:
            snap = p.predict(*v[:3])[1]
            y = f.step(*v[:3])
            out.append((snap, f.p.tobytes(), y.tobytes()))
        return out

    before = [r[4] for r in entries]
    good = replay(clean, True)
    assert before == replay(archive, False) and good == replay(clean, True)
    return sum(
        q.rank(np.frombuffer(u[0][2])) != q.rank(np.frombuffer(v[0][2]))
        for u, v in zip(before, good, strict=True)
    )


def run(seed, k, kind, interrupt, coef, flips, models, compact):
    left, right = [
        collect(seed, k, kind, interrupt, coef, flips, models, compact, j)
        for j in (True, False)
    ]
    routes = {n: (0, n) for n in left[2][0][3]}
    routes.update(fm=(1, "memory"), fixed=(1, "fixed"))
    first = 20
    for i, (u, v) in enumerate(zip(left[2], right[2], strict=True)):
        if u[0][2] != v[0][2]:
            first = i
            break
        assert u[0][7] == v[0][7] and u[4] == v[4]
    out, rows = score([(w[1], w[2]) for w in (left, right)], routes)
    changed = [verify(w[0], coef, flips, models, compact, w[2]) for w in (left, right)]
    out.update(
        kind=kind,
        interrupt=interrupt,
        corrupt=any(flips),
        damage=classify(flips),
        error=max(left[-1], right[-1]),
        revised=changed[0],
        second=changed[1],
        first=first,
        patterns=[code(v[0]) for v in rows],
    )
    return out


@torch.enable_grad()
def train(first, coef, n=8):
    data = samples(first, coef, n)
    rng = a.stream(first, 137, 0)
    init = [
        torch.from_numpy(
            rng.normal(size=z) / np.sqrt(z[0]) if len(z) > 1 else np.zeros(z)
        )
        for z in SHAPES
    ]
    init[-2] = torch.zeros_like(init[-2])
    init[-1] = torch.from_numpy(BASE.copy())
    models = {}
    history = {}
    for tag in ("memory", "local", "readout"):
        params = [t.clone().requires_grad_() for t in init]
        optimizer = torch.optim.Adam(params, lr=0.01)
        curve = []
        for _ in range(8):
            optimizer.zero_grad()
            loss = loss_at(data, params, tag)
            curve.append(loss.item())
            loss.backward()
            optimizer.step()
        models[tag] = [z.detach().numpy().copy() for z in params]
        history[tag] = curve
    return models, history


def study(seeds):
    first = seeds[0]
    fit = m.fit(first + 50000)
    models, curves = train(first + 60000, fit[1])
    compact = fold(models["memory"])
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
                compact,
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
