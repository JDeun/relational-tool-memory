"""Calibrate a cause-discriminating intervention with time-matched services."""

import json

import numpy as np
from rtm_repair_memodaydory_evenwoodlark import (
    Adjust,
    Exact,
    Mix,
    a,
    choose,
    classify,
    damage,
    evaluate,
    future,
    initial,
    invert,
    m,
    moments,
    prepare,
    q,
    release,
    replay,
    schedule,
    score,
    transfer,
    transition,
    variant,
    votes,
    x,
)
from rtm_repair_memodaydory_evenwoodlark import (
    train as fit_core,
)
from rtm_repair_memodaydory_willowcoastrobin import d

SEEDS = range(315101001, 315101009)


def train(first, coef, n=8):
    models, curves = fit_core(first, coef, n)
    channels = []
    signs = []
    for seed in range(first + 10000, first + 10000 + n):
        cs, ss = [], []
        for k in range(2):
            events = release(
                seed, k, q.u.KINDS[0], False, x.truth(seed, k), seed, schedule(seed, k)
            )
            transfer(events, k, [False] * 4)
            cc, sc = [], []
            for event in events:
                pre = prepare(event, x.law(k))
                row, _ = q.tools.observe(event, pre, 0)
                cc.append(d.like(row, q.bits(event)[0]))
                sc.append(2 * int(row[6]) - 1)
            cs.append(cc)
            ss.append(sc)
        channels.append(cs)
        signs.append(ss)
    models["service"] = np.asarray(channels)
    models["bits"] = np.asarray(signs)
    assert models["bits"].shape == (n, 2, 20) and np.all(abs(models["bits"]) == 1)
    return models, curves


POLICIES = (
    "memory",
    "early",
    "timed",
    "original",
    "ideal",
    "spread",
    "least",
    "proxy",
    "repeat",
    "random",
    "lex",
)


def decide(b, ref, event, masks, pre, models, coin, risk):
    tab = pre[2][:, 0, 0].sum(2)
    now = np.stack([tab, q.swap(tab, masks[0])])
    state = np.stack([invert(z) for z in b.v])
    assert np.max(abs(state - ref.p)) < 1e-10
    bits = event[3]

    def project(signs, channels):
        return np.mean(
            [
                [
                    future(state, now, b, v, {"signs": si, "channels": ch})
                    for v in bits[:2]
                ]
                for si, ch in zip(signs, channels, strict=True)
            ],
            0,
        )

    def group(flag, start):
        return project(
            models["bits"][:, flag, start : start + 2],
            models["service"][:, flag, start : start + 3],
        )

    gains = group(risk, 9)
    criteria = {
        "memory": gains[:, 1],
        "early": group(0, 0)[:, 1],
        "timed": group(0, 9)[:, 1],
        "original": project(models["signs"], models["channels"])[:, 1],
        "ideal": gains[:, 0],
        "spread": gains[:, 2],
    }
    picks = {k: q.rank(v) for k, v in criteria.items()}
    picks.update(
        least=q.rank(-gains[:, 1]),
        lex=0,
        random=int(coin),
        repeat=int(2 * int(bits[0]) - 1 != b.last[-1]),
        proxy=choose(b, ref, bits, "memory", coin)[0],
    )
    return picks, {k: float(v[1] - v[0]) for k, v in criteria.items()}


def collect(seed, k, kind, interrupt, coef, flips, models, tag, rand):
    pattern = schedule(seed, k)
    events = release(seed, k, kind, interrupt, x.truth(seed, k), seed, pattern)
    ar, logs = transfer(events, k % 2, flips)
    p = initial(ar, coef)
    bank = {
        tag: Mix(p, ar, models["memory"], tag)
        for tag in ("memory", "erase", "reset", "readout")
    }
    bank["adjust"] = Adjust(p, ar, models["adjust"], "adjust")
    decisions = {}
    gap = {}
    b = bank["memory"]
    fixed = moments(p)
    ref = Exact(p, ar, models["memory"])
    entries = []
    prob = []
    error = nll = 0.0
    for t, event in enumerate(events):
        pre = prepare(event, x.law(k % 2))
        masks = q.bits(event)
        pred, dup = votes(fixed, masks, pre)
        i = q.rank(pred.max(2).sum(1))
        if t == 8 and dup and i == 0:
            assert np.array_equal(pred[0], pred[1]) and event[3][0] != event[3][1]
            decisions, gap = decide(b, ref, event, masks, pre, models, rand[t], k % 2)
            i = decisions["memory"] ^ tag
        if 9 <= t < 12:
            i = 0
        row, known = q.tools.observe(event, pre, i)
        mask = masks[i]
        pack = q.v.packet(row, known, pre[2])
        pred = {tag: g.see(row, mask, pack) for tag, g in bank.items()}
        pred["fixed"], fixed, _, _ = transition(fixed, row, mask, pack)
        pred["direct"] = ref.see(row, mask, pack)
        y = pred["memory"]
        error = max(
            error,
            float(abs(pred["direct"] - y).max()),
            float(abs(b.v - np.stack([moments(z) for z in ref.p])).max()),
            float(abs(b.belief - ref.belief).max()),
        )
        assert q.rank(y) == q.rank(pred["direct"]) and error < 1e-10
        prob.append(b.belief)
        nll -= float(np.log(b.evidence))
        entries.append((row, mask, pack, pred, b.snap(y)))
    return ar, logs, entries, error, prob, decisions, nll, gap


def run(seed, k, kind, interrupt, coef, flips, models):
    rand = a.stream(seed, 144, k).integers(2, size=20)
    paths = [
        collect(seed, k, kind, interrupt, coef, flips, models, j, rand)
        for j in range(2)
    ]
    ar, _, entries, _, prob, choices, nll, gap = paths[0]
    assert choices == paths[1][5] and gap == paths[1][7]
    assert all(x[4] == y[4] for x, y in zip(entries[:8], paths[1][2][:8], strict=True))
    assert all(
        u[0][2] == v[0][2] == 0
        for u, v in zip(entries[9:12], paths[1][2][9:12], strict=True)
    )
    routes = {key: (0, key) for key in entries[0][3]}
    for name in POLICIES[1:]:
        routes[name] = (choices.get(name, 0) ^ choices.get("memory", 0), "memory")
    out, rows = score([(p[1], p[2]) for p in paths], routes)
    labels = schedule(seed, k)[3:23]
    ids = {
        key: evaluate(paths[idx][4][9:12], labels[9:12])
        for key, (idx, _) in routes.items()
        if key in POLICIES
    }
    best = choices.get("memory", 0)
    risks = [
        evaluate(paths[idx ^ best][4][9:12], labels[9:12])["brier"] / 3
        for idx in range(2)
    ]
    assert choices or risks[0] == risks[1]
    out.update(
        gain=gap,
        actual=risks[0] - risks[1],
        choices=choices,
        risks=risks,
        eligible=int(bool(choices)),
        divergence=int(bool(choices) and choices["memory"] != choices["spread"]),
        gap=abs(gap.get("memory", 0)),
        active=q.a.summary(rows[9:12], tuple(routes)),
        ident=ids,
    )
    error = max(v[3] for v in paths)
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
        mixed=evaluate(prob, labels),
        after_first=evaluate(prob[1:], labels[1:]),
        first_id=evaluate(prob[:1], labels[:1]),
        cause=int(labels[0]),
        nll=nll,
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
