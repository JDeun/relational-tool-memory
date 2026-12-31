"""Let each transfer model control its own requests and future observations."""

import json

import numpy as np
from rtm_repair_memodaydory_dustygrovejay import (
    a,
    advance,
    assignment,
    collect,
    d,
    decode,
    h,
    learn,
    m,
    online,
    own,
    project,
    q,
    start,
    x,
)
from rtm_repair_memodaydory_fairmistowl import update

SEEDS = range(292901001, 292901009)


def compact(events, archive, flag, coef, models, tag):
    states, w, signs = start(archive, coef)
    b, rho, _ = project(states, w)
    if tag == "discard":
        b = states[2]
    ref = b
    law = x.law(flag)
    entries = []
    gamma = {"memory": models[0][0], "bias": models[1][0]}.get(tag, np.zeros(3))
    for event in events:
        gm = m.marginal(b)
        pre = q.tools.prepare(event, law, gm.sum(0))
        masks = q.bits(event)
        p = x.forecast(gm, masks, pre[2], pre[4])
        alt = x.forecast(m.marginal(ref), masks, pre[2], pre[4])
        i = x.select(p)
        assert i == x.select(alt) and abs(p - alt).max() < 1e-10
        row, known = q.tools.observe(event, pre, i)
        pack = q.v.packet(row, known, pre[2])
        mask = masks[i]
        signs.append(row[6])
        obs = m.expand(d.like(row, mask))
        sign = d.match(signs)
        ans = decode(b, obs, mask, pack)
        direct = own.answer(alt, i, row[7][1])
        assert abs(ans - direct).max() < 1e-10 and q.rank(ans) == q.rank(direct)
        b, _ = advance(b, rho, obs, sign, coef, gamma, tag == "bias")
        ref, _ = advance(ref, rho, obs, sign, coef, gamma, tag == "bias", True)
        assert abs(ref - b).max() < 1e-10
        snap = (b.tobytes(), rho.tobytes(), tuple(signs), ans.tobytes())
        entries.append((row, mask, pack, {"memory": ans, "direct": direct}, snap))
    return entries


def replay(archive, entries, coef, models, certain=False, write=False):
    sep = start(archive, coef, certain=certain)
    b, rho, _ = project(*sep[:2])
    plain = b
    snaps = []
    for row, mask, pack, pred, _ in entries:
        sep, answers, _ = update(*sep, row, mask, pack, coef)
        agree = d.match(sep[2])
        obs = m.expand(d.like(row, mask))
        ans = decode(b, obs, mask, pack)
        if certain:
            assert abs(ans - answers["memory"]).max() < 1e-10
        if write:
            pred["shared_plain"] = decode(plain, obs, mask, pack)
            pred["shared_separate"] = answers["memory"]
        plain = m.transition(plain, obs, agree, coef)[0]
        b = advance(b, rho, obs, agree, coef, models[0][0])[0]
        snaps.append((b.tobytes(), rho.tobytes(), tuple(sep[2]), ans.tobytes()))
    return snaps


def run(seed, k, kind, interrupt, coef, corrupt, models):
    tags = ("memory", "bias", "plain", "discard", "separate")
    paths = []
    for tag in tags:
        events = h.release(seed, k, kind, interrupt, x.truth(seed, k), seed)
        archive, logs = collect(events, k % 2, corrupt)
        entries = (
            online(events, archive, k % 2, coef)[0]
            if tag == "separate"
            else compact(events, archive, k % 2, coef, models, tag)
        )
        paths.append((archive, logs, entries))
    archive, _, main = paths[0]
    original = [v[-1] for v in main]
    assert replay(archive, main, coef, models, write=True) == original
    own.grade([logs + [(v[0], v[3]) for v in entries] for _, logs, entries in paths])
    fixed = [(t, y ^ int(corrupt), bit) for t, y, bit in archive]
    good = replay(fixed, main, coef, models, True)
    assert original == replay(archive, main, coef, models) and good == replay(
        fixed, main, coef, models, True
    )
    routes = {key: (0, key) for key in main[0][3]}
    routes.update({tag: (j, "memory") for j, tag in enumerate(tags) if j})
    rows = [
        q.v.c.record([(e[0], e[3]) for e in vs], routes, False, n)
        for n, vs in enumerate(zip(*(p[2] for p in paths), strict=True))
    ]
    out = q.a.summary(rows, tuple(routes))
    first = [
        next((j + 5 for j in range(20) if path[2][j][0][2] != main[j][0][2]), 0)
        for path in paths
    ]
    out.update(kind=kind, interrupt=interrupt, corrupt=corrupt, first=first)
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
