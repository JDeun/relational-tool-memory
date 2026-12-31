"""Learn an evidence reliability input to a shared recurrent transition."""

import json

import numpy as np
import torch
from rtm_repair_memodaydory_firrockswift import (
    a,
    assignment,
    certify,
    collect,
    d,
    h,
    m,
    online,
    own,
    project,
    q,
    start,
    x,
)

SEEDS = range(292701001, 292701009)


def step(b, rho, obs, sign, coef, gamma, blind):
    mass = b * obs
    norm = mass.sum((1, 2, 3, 4))
    p = mass / norm[:, None, None, None, None]

    def group(t):
        return torch.einsum("bcg,cgj->bj", t.sum((2, 4)), m.PROJ)

    w = group(p)
    t = (rho * p.sum((1, 4))).sum((1, 2))
    u = torch.ones_like(t) if blind else 4 * t * (1 - t)
    features = torch.stack(
        (torch.ones_like(sign), w.square().sum(1), (group(b) - w).abs().sum(1), sign), 1
    )
    rates = torch.sigmoid(b.new_tensor(m.LOGIT) + features @ coef + u[:, None] * gamma)
    i, j, z = [rates[:, k, None, None, None] for k in range(3)]
    v0, v1, v2, v3 = p.unbind(1)
    moved = torch.stack(
        ((1 - i) * v0, (1 - j) * v1 + i * v0, v2 + j * v1 / 2, v3 + j * v1 / 2), 1
    )
    return (1 - z[:, None]) * moved + z[:, None] * moved.flip(-1), norm


def training(seed, i, k, coef, flip):
    events = h.release(
        seed, k, q.u.KINDS[(i + k) % 4], (i + k) % 8 >= 4, x.truth(seed, k), seed
    )
    archive, _ = collect(events, k % 2, flip)
    states, w, signs = start(archive, coef)
    b, rho, _ = project(states, w)
    plan = a.stream(seed, 133, k).integers(3, size=20)
    seq = []
    for event, target in zip(events, plan, strict=True):
        pre = q.tools.prepare(event, x.law(k % 2), m.marginal(m.initial()).sum(0))
        row, _ = q.tools.observe(event, pre, int(target))
        signs.append(row[6])
        seq.append((m.expand(d.like(row, q.bits(event)[target])), d.match(signs)))
    return b, rho, seq


@torch.enable_grad()
def learn(first, coef, n=8):
    data = [
        training(first + i, i, k, coef, assignment(first, k)[i])
        for i in range(n)
        for k in range(8)
    ]
    initial, rho, logs = zip(*data, strict=True)
    initial, rho = [torch.from_numpy(np.stack(t)) for t in (initial, rho)]
    seq = [
        [torch.from_numpy(np.stack(s)) for s in zip(*batch, strict=True)]
        for batch in zip(*logs, strict=True)
    ]
    models = []
    for blind in (False, True):
        gamma = torch.zeros(3, dtype=torch.float64, requires_grad=True)
        optimizer = torch.optim.Adam([gamma], lr=0.04)
        curve = []
        for _ in range(48):
            optimizer.zero_grad()
            b = initial
            obj = []
            for obs, sign in seq:
                b, norm = step(b, rho, obs, sign, coef, gamma, blind)
                obj.append(-norm.log().mean())
            loss = torch.stack(obj).mean()
            curve.append(loss.item())
            loss.backward()
            optimizer.step()
        models.append((gamma.detach().numpy(), curve))
    return models


def advance(b, rho, obs, sign, coef, gamma, blind=False, external=False):
    mass = b * obs
    p = mass / mass.sum()
    t = float((rho * p.sum((0, 3))).sum())
    hval = 1.0 if blind else 4 * t * (1 - t)
    if external:
        w = m.marginal(p).sum((0, 2))
        f = np.array([1.0, w @ w, abs(w - m.marginal(b).sum((0, 2))).sum(), sign])
        rates = 1 / (1 + np.exp(-m.LOGIT - f @ coef.numpy() - hval * gamma))
        return m.direct(b, obs, rates), t
    offset = coef.clone()
    offset[0] += torch.from_numpy(hval * gamma)
    return m.transition(b, obs, sign, offset)[0], t


def decode(b, obs, mask, pack):
    z = b * obs
    return m.read(z / z.sum(), mask, pack)


def apply(archive, entries, coef, models, certain=False, write=False):
    states, w, signs = start(archive, coef, certain=certain)
    b, rho, _ = project(states, w)
    ref = plain = bias = last = b
    gamma, intercept = [v[0] for v in models]
    trust = [float(w[0])]
    snap = []
    movement = []
    for row, mask, pack, pred, *_ in entries:
        signs.append(row[6])
        agree = d.match(signs)
        obs = m.expand(d.like(row, mask))
        ans, direct, neutral, constant, once = [
            decode(v, obs, mask, pack) for v in (b, ref, plain, bias, last)
        ]
        assert abs(ans - direct).max() < 1e-10 and q.rank(ans) == q.rank(direct)
        if certain:
            assert abs(ans - pred["oracle"]).max() < 1e-10
        if write:
            pred["separate"] = pred["memory"]
            pred["memory"] = ans
            pred["direct"] = direct
            pred.update(plain=neutral, bias=constant, last=once)
        b, u = advance(b, rho, obs, agree, coef, gamma)
        ref, v = advance(ref, rho, obs, agree, coef, gamma, external=True)
        assert abs(u - v) < 1e-10 and abs(b - ref).max() < 1e-10
        last = advance(plain, rho, obs, agree, coef, gamma)[0]
        plain = m.transition(plain, obs, agree, coef)[0]
        bias = advance(bias, rho, obs, agree, coef, intercept, True)[0]
        movement.append(float(abs(b - plain).sum() / 2))
        trust.append(u)
        snap.append((b.tobytes(), rho.tobytes(), tuple(signs), ans.tobytes()))
    return snap, trust, movement


def run(seed, k, kind, interrupt, coef, corrupt, models):
    events = h.release(seed, k, kind, interrupt, x.truth(seed, k), seed)
    archive, logs = collect(events, k % 2, corrupt)
    entries, _ = online(events, archive, k % 2, coef)
    base = [
        (row, mask, pack, pred.copy(), g, snap)
        for row, mask, pack, pred, g, snap in entries
    ]
    original, trust, movement = apply(archive, entries, coef, models, write=True)
    own.grade([logs + [(v[0], v[3]) for v in entries]])
    for line in (base, entries):
        for v in line:
            v[3]["oracle"] = v[3]["invert" if corrupt else "retain"]
    damage = certify(archive, base, coef, corrupt)
    fixed = [(t, y ^ int(corrupt), bit) for t, y, bit in archive]
    good = apply(fixed, entries, coef, models, True)[0]
    assert (
        original == apply(archive, entries, coef, models)[0]
        and good == apply(fixed, entries, coef, models, True)[0]
    )
    routes = {key: (0, key) for key in entries[0][3]}
    rows = [
        q.v.c.record([(v[0], v[3])], routes, False, n) for n, v in enumerate(entries)
    ]
    out = q.a.summary(rows, tuple(routes))
    out.update(
        kind=kind,
        interrupt=interrupt,
        corrupt=corrupt,
        damage=damage,
        trust=trust,
        movement=movement,
    )
    return out


def batch(first, i, coef, models):
    return [
        run(
            first + i,
            k,
            q.u.KINDS[(i + k) % 4],
            (i + k) % 8 >= 4,
            coef,
            assignment(first, k)[i],
            models,
        )
        for k in range(8)
    ]


def study(seeds):
    assert len(seeds) == 8 and list(seeds) == list(range(seeds[0], seeds[0] + 8))
    fit = m.fit(seeds[0] + 50000)
    models = learn(seeds[0] + 60000, fit[1])
    reports = [batch(seeds[0], i, fit[1], models) for i in range(8)]
    return {
        "version": a.version(),
        "batches": reports,
        "fit": [v.tolist() for v in fit],
        "trained": [(g.tolist(), curve) for g, curve in models],
    }


if __name__ == "__main__":
    print(json.dumps(study(SEEDS), sort_keys=True, allow_nan=False))
