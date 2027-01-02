"""Deploy each learned 16-channel state on a fresh instance of the same task."""

import json

from rtm_repair_memodaydory_copperpinefinch import (
    Filter,
    Reader,
    a,
    assignment,
    collect,
    d,
    grade,
    h,
    learn,
    live,
    m,
    q,
    read,
    restore,
    x,
)

SEEDS = range(294701001, 294701009)
TAGS = (
    "memory",
    "late",
    "isolated",
    "ablated",
    "negative",
    "empty",
    "plain",
    "separate",
    "discard",
)


def neural(events, archive, flag, models, tag):
    agent = Reader(archive, models, tag)
    law = x.law(flag)
    entries = []
    for event in events:
        g = agent.prior.reshape(2, 10, 2)
        pre = q.tools.prepare(event, law, g.sum(0))
        masks = q.bits(event)
        p = x.forecast(g, masks, pre[2], pre[4])
        idx = x.select(p)
        if tag == "memory":
            alt = x.forecast(agent.direct.reshape(2, 10, 2), masks, pre[2], pre[4])
            agent.err = max(agent.err, float(abs(p - alt).max()))
            assert idx == x.select(alt) and agent.err < 1e-10
        row, known = q.tools.observe(event, pre, idx)
        pack = q.v.packet(row, known, pre[2])
        mask = masks[idx]
        ans, snap = agent.predict(row, mask, pack)
        if tag != "memory":
            ans = {"memory": ans[tag]}
        entries.append((row, mask, pack, ans, snap))
    return entries, agent.err


def run(seed, k, kind, interrupt, coef, corrupt, models):
    paths = {}
    errors = []
    for tag in TAGS:
        events = h.release(seed, k, kind, interrupt, x.truth(seed, k), seed)
        archive, logs = collect(events, k % 2, corrupt)
        if tag in ("plain", "separate", "discard"):
            e, err = live(events, archive, k % 2, coef, tag)
        else:
            e, err = neural(events, archive, k % 2, models, tag)
        paths[tag] = (archive, logs, e)
        errors.append(err)
    archive, _, main = paths["memory"]
    plain = Filter(archive, coef, "memory", verify=False)
    iso = Reader(archive, models, "isolated")
    for row, mask, pack, pred, _ in main:
        pred["shared_plain"] = read(
            plain.advance([d.like(row, mask)], row[6]), mask, pack
        )
        pred["shared_isolated"] = iso.predict(row, mask, pack)[0]["isolated"]
    out = grade(paths)
    changes = restore(archive, main, models, [corrupt] * 4, [v[-1] for v in main])
    first = {
        tag: next((j + 5 for j in range(20) if p[2][j][0][2] != main[j][0][2]), 0)
        for tag, p in paths.items()
    }
    out.update(
        kind=kind,
        interrupt=interrupt,
        corrupt=corrupt,
        error=max(errors),
        revised=changes,
        first=first,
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
    models, stats = learn(seeds[0] + 60000)
    reports = [batch(seeds[0], i, fit[1], models) for i in range(8)]
    return {
        "version": a.version(),
        "batches": reports,
        "fit": [v.tolist() for v in fit],
        "stats": stats,
        "models": {k: [v.tolist() for v in vs] for k, vs in models.items()},
    }


if __name__ == "__main__":
    print(json.dumps(study(SEEDS), sort_keys=True, allow_nan=False))
