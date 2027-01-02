"""Let individual relation classes modulate transport at equal mean disagreement."""

import json

import numpy as np
import torch
from rtm_repair_memodaydory_dustygrovejay import (
    a,
    advance,
    assignment,
    certify,
    collect,
    d,
    decode,
    h,
    m,
    online,
    own,
    project,
    q,
    start,
    x,
)

SEEDS = range(293101001, 293101009)


def step(b, rho, obs, sign, coef, gamma, mode):
    mass = b * obs
    norm = mass.sum((1, 2, 3, 4))
    p = mass / norm[:, None, None, None, None]

    def group(t):
        return torch.einsum("bcg,cgj->bj", t.sum((2, 4)), m.PROJ)

    w = group(p)
    t = (rho * p.sum((1, 4))).sum((1, 2))
    v = t[:, None, None]
    if mode == "local":
        u = 2 * (rho * (1 - v) + (1 - rho) * v)
    elif mode == "global":
        u = 4 * v * (1 - v)
    else:
        u = torch.ones_like(v)
    features = torch.stack(
        (torch.ones_like(sign), w.square().sum(1), (group(b) - w).abs().sum(1), sign), 1
    )
    rates = torch.sigmoid(
        (b.new_tensor(m.LOGIT) + features @ coef)[:, None, None, :]
        + u[:, :, :, None] * gamma
    )
    i, j, z = [rates[:, :, :, k, None] for k in range(3)]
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
    for mode in ("local", "global", "bias"):
        gamma = torch.zeros(3, dtype=torch.float64, requires_grad=True)
        optimizer = torch.optim.Adam([gamma], lr=0.04)
        curve = []
        for _ in range(48):
            optimizer.zero_grad()
            b = initial
            obj = []
            for obs, sign in seq:
                b, norm = step(b, rho, obs, sign, coef, gamma, mode)
                obj.append(-norm.log().mean())
            loss = torch.stack(obj).mean()
            curve.append(loss.item())
            loss.backward()
            optimizer.step()
        models.append((gamma.detach().numpy(), curve))
    return models


def condition(p, rho, roll=False):
    joint = p.sum((0, 3))
    v = float((joint * rho).sum())
    local = np.roll(rho, 1, axis=1) if roll else rho
    hval = 2 * (local * (1 - v) + (1 - local) * v)
    if not roll:
        assert abs((joint * hval).sum() - 4 * v * (1 - v)) < 1e-10
    return hval, v


def transport(b, rho, obs, sign, coef, gamma, roll=False):
    mass = b * obs
    p = mass / mass.sum()
    w = m.marginal(p).sum((0, 2))
    feat = np.array([1.0, w @ w, abs(w - m.marginal(b).sum((0, 2))).sum(), sign])
    u, _ = condition(p, rho, roll)
    i, j, z = np.moveaxis(
        1 / (1 + np.exp(-m.LOGIT - feat @ coef.numpy() - u[:, :, None] * gamma)), 2, 0
    )[..., None]
    orig, once, again, back = p
    y = np.stack(
        [
            (1 - i) * orig,
            (1 - j) * once + i * orig,
            again + j * once / 2,
            back + j * once / 2,
        ]
    )
    return (1 - z) * y + z * y[..., ::-1]


def matrix(b, rho, obs, sign, coef, gamma):
    p = b * obs
    p = p / p.sum()
    old = m.marginal(b).sum((0, 2))
    now = m.marginal(p).sum((0, 2))
    v = (p * rho[None, :, :, None]).sum()
    z = 2 * (v + rho - 2 * v * rho)
    feat = np.array([1.0, np.square(now).sum(), abs(now - old).sum(), sign])
    logits = feat @ coef.numpy() + m.LOGIT
    u, v, f = 1 / (1 + np.exp(-logits[:, None, None] - gamma[:, None, None] * z))
    mat = np.zeros((2, 10, 4, 4))
    mat[:, :, 0, 0] = 1 - u
    mat[:, :, 0, 1] = u
    mat[:, :, 1, 1] = 1 - v
    mat[:, :, 1, 2] = mat[:, :, 1, 3] = v / 2
    mat[:, :, 2, 2] = mat[:, :, 3, 3] = 1.0
    flip = np.stack([1 - f, f, f, 1 - f], -1).reshape(2, 10, 2, 2)
    return np.einsum("chgm,hgcj,hgmt->jhgt", p, mat, flip)


def apply(archive, entries, coef, models, certain=False, write=False):
    states, w, signs = start(archive, coef, certain=certain)
    b, rho, _ = project(states, w)
    ref = plain = bias = shared = rolled = b
    gamma, common, intercept = [v[0] for v in models]
    snap = []
    distance = []
    for row, mask, pack, pred, *_ in entries:
        signs.append(row[6])
        agree = d.match(signs)
        obs = m.expand(d.like(row, mask))
        ans, direct, neutral, constant, global_ans, misplaced = [
            decode(v, obs, mask, pack) for v in (b, ref, plain, bias, shared, rolled)
        ]
        assert abs(ans - direct).max() < 1e-10 and q.rank(ans) == q.rank(direct)
        if certain:
            assert abs(ans - pred["oracle"]).max() < 1e-10
        if write:
            pred["separate"] = pred["memory"]
            pred.update(
                memory=ans,
                direct=direct,
                plain=neutral,
                bias=constant,
                shared=global_ans,
                rolled=misplaced,
            )
        b = transport(b, rho, obs, agree, coef, gamma)
        ref = matrix(ref, rho, obs, agree, coef, gamma)
        assert (
            abs(b - ref).max() < 1e-10 and b.min() >= 0 and abs(b.sum() - 1.0) < 1e-10
        )
        if write:
            rolled = transport(rolled, rho, obs, agree, coef, gamma, True)
            plain = m.transition(plain, obs, agree, coef)[0]
            bias = advance(bias, rho, obs, agree, coef, intercept, True)[0]
            shared = advance(shared, rho, obs, agree, coef, common)[0]
            distance.append(float(abs(shared - b).sum() / 2))
        snap.append((b.tobytes(), rho.tobytes(), tuple(signs), ans.tobytes()))
    return snap, distance


def run(seed, k, kind, interrupt, coef, corrupt, models):
    events = h.release(seed, k, kind, interrupt, x.truth(seed, k), seed)
    archive, logs = collect(events, k % 2, corrupt)
    entries, _ = online(events, archive, k % 2, coef)
    base = [
        (row, mask, pack, pred.copy(), g, snap)
        for row, mask, pack, pred, g, snap in entries
    ]
    original, contrast = apply(archive, entries, coef, models, write=True)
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
        contrast=contrast,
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
