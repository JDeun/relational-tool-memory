"""Live checks using only 34 distinct stage and initial-partition pairs."""

import json

import numpy as np
from rtm_repair_memodaydory_hillsagelark import (
    a,
    assignment,
    collect,
    d,
    decode,
    h,
    learn,
    m,
    matrix,
    online,
    own,
    project,
    q,
    start,
    transport,
    x,
)
from rtm_repair_memodaydory_sunnyarchwren import compact

SEEDS = range(293301001, 293301009)


def index():
    keys = []
    table = np.empty((4, 10), int)
    for c in range(4):
        for g in range(10):
            stage = 0 if g == 3 else 2 if c == 3 and g in (1, 5, 8) else c
            key = (stage, g)
            assert m.GROUP[stage, g] == m.GROUP[c, g]
            if key not in keys:
                keys.append(key)
            table[c, g] = keys.index(key)
    assert len(keys) == 34
    return (
        table,
        np.array([g for c, g in keys]),
        np.array([m.GROUP[c, g] for c, g in keys]),
    )


LINK, ORIGIN, CURRENT = index()
ACTIVE = np.flatnonzero(np.arange(10) != 3)
SRC, MID, AGAIN, BACK = LINK[:, ACTIVE]


def pack_state(b):
    t = np.zeros((34, 2, 2))
    np.add.at(t, LINK.ravel(), b.transpose(0, 2, 1, 3).reshape(40, 2, 2))
    return t


def marginal(t):
    x = np.zeros((10, 2, 2))
    np.add.at(x, CURRENT, t)
    return x.transpose(1, 0, 2)


def propagate(t, rho, likelihood, sign, coef, gamma):
    p = t * likelihood[:, CURRENT].transpose(1, 0, 2)
    p /= p.sum()
    w = marginal(p).sum((0, 2))
    old = marginal(t).sum((0, 2))
    v = float((rho[:, ORIGIN].T * p.sum(2)).sum())
    u = 2 * (rho * (1 - v) + (1 - rho) * v)
    base = m.LOGIT + np.array([1.0, w @ w, abs(w - old).sum(), sign]) @ coef.numpy()
    rates = 1 / (1 + np.exp(-base - u[:, :, None] * gamma))
    move = p[SRC] * rates[:, ACTIVE, 0].T[:, :, None]
    branch = p[MID] * rates[:, ACTIVE, 1].T[:, :, None]
    y = p.copy()
    y[SRC] -= move
    y[MID] += move - branch
    y[AGAIN] += branch / 2
    y[BACK] += branch / 2
    flip = rates[:, ORIGIN, 2].T[:, :, None]
    out = (1 - flip) * y + flip * y[..., ::-1]
    assert out.min() >= -1e-14 and abs(out.sum() - 1) < 1e-10
    return out, v, marginal(p)


def execute(archive, coef, gamma, flag, events=None, known=None, certain=False):
    states, w, signs = start(archive, coef, certain=certain)
    b, rho, _ = project(states, w)
    ref = b
    t = pack_state(b)
    law = x.law(flag)
    entries, snaps = [], []
    worst = 0.0

    def equal(v, *others):
        nonlocal worst
        for z in others:
            worst = max(worst, float(np.max(abs(np.asarray(v) - z))))
            assert worst < 1e-10

    for event in events if known is None else known:
        gm = marginal(t)
        equal(gm, m.marginal(b), m.marginal(ref))
        if known is None:
            pre = q.tools.prepare(event, law, gm.sum(0))
            masks = q.bits(event)
            forecasts = [
                x.forecast(g, masks, pre[2], pre[4])
                for g in (gm, m.marginal(b), m.marginal(ref))
            ]
            equal(*forecasts)
            i = x.select(forecasts[0])
            assert i == x.select(forecasts[1]) == x.select(forecasts[2])
            row, visible = q.tools.observe(event, pre, i)
            pack = q.v.packet(row, visible, pre[2])
            mask = masks[i]
        else:
            row, mask, pack = event[:3]
        signs.append(row[6])
        sign = d.match(signs)
        likelihood = d.like(row, mask)
        t, v, posterior = propagate(t, rho, likelihood, sign, coef, gamma)
        ans = (posterior[0] + q.swap(posterior[1], mask)).ravel() @ pack[2]
        obs = m.expand(likelihood)
        for full in (b, ref):
            post = full * obs
            post /= post.sum()
            equal(v, (post.sum((0, 3)) * rho).sum())
            equal(posterior, m.marginal(post))
        raw = decode(b, obs, mask, pack)
        direct = decode(ref, obs, mask, pack)
        equal(ans, raw, direct)
        assert q.rank(ans) == q.rank(raw) == q.rank(direct)
        b = transport(b, rho, obs, sign, coef, gamma)
        ref = matrix(ref, rho, obs, sign, coef, gamma)
        equal(t, pack_state(b), pack_state(ref))
        equal(marginal(t), m.marginal(b), m.marginal(ref))
        snaps.append((t.tobytes(), rho.tobytes(), tuple(signs), ans.tobytes()))
        entries.append(
            (row, mask, pack, {"memory": ans, "direct": direct, "full": raw})
        )
    assert len(entries) == 20
    return entries, snaps, worst


def run(seed, k, kind, interrupt, coef, corrupt, models):
    tags = ("memory", "global_policy", "bias", "plain", "discard", "separate")
    paths = []
    for tag in tags:
        stream = h.release(seed, k, kind, interrupt, x.truth(seed, k), seed)
        archive, logs = collect(stream, k % 2, corrupt)
        if tag == "memory":
            entries, saved, err = execute(
                archive, coef, models[0][0], k % 2, events=stream
            )
        elif tag == "separate":
            entries = online(stream, archive, k % 2, coef)[0]
        else:
            entries = compact(
                stream,
                archive,
                k % 2,
                coef,
                models[1:],
                "memory" if tag == "global_policy" else tag,
            )
        paths.append((archive, logs, entries))
    own.grade([logs + [(v[0], v[3]) for v in entries] for _, logs, entries in paths])
    archive, _, main = paths[0]
    fixed = [(t, y ^ int(corrupt), bit) for t, y, bit in archive]

    def replay(z, flag):
        _, snaps, error = execute(
            z, coef, models[0][0], k % 2, known=main, certain=flag
        )
        return snaps, error

    good, e = replay(fixed, True)
    old, f = replay(archive, False)
    again, g = replay(fixed, True)
    assert saved == old and good == again
    routes = {key: (0, key) for key in main[0][3]}
    routes.update({tag: (j, "memory") for j, tag in enumerate(tags) if j})
    rows = [
        q.v.c.record([(v[0], v[3]) for v in frames], routes, False, n)
        for n, frames in enumerate(zip(*(p[2] for p in paths), strict=True))
    ]
    out = q.a.summary(rows, tuple(routes))
    out.update(
        kind=kind,
        interrupt=interrupt,
        corrupt=corrupt,
        error=max(err, e, f, g),
        changes=sum(u[-1] != v[-1] for u, v in zip(saved, good, strict=True)),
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
