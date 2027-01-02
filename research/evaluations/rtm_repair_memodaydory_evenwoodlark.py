"""Evaluate information for the initial cause and for a fading reader."""

import json

import numpy as np
from rtm_repair_memodaydory_blueheathfinch import invert
from rtm_repair_memodaydory_eveningcoastlark import Exact as Adjust
from rtm_repair_memodaydory_frostmereowl import choose
from rtm_repair_memodaydory_willowcoastrobin import (
    GROUP,
    MASS,
    SIDES,
    Exact,
    Mix,
    a,
    classify,
    damage,
    evaluate,
    initial,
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

SEEDS = range(312901001, 312901009)


from rtm_repair_memodaydory_ravenhaylark import train


def gains(z, origin, mark):
    # Rows are response prefixes; columns are the initial four causes.
    joint = z.sum((2, 3, 4, 5))
    mass = joint.sum(1, keepdims=True)
    col = origin.sum(1, keepdims=True)
    prior = origin / np.maximum(col, 1e-30)
    prior = np.tile(prior, (len(z) // 2, 1))
    exact = joint / np.maximum(mass, 1e-30)
    read = z.sum((1, 3, 4, 5)) @ mark.T / np.maximum(mass, 1e-30)
    assert np.max(abs(joint.reshape(-1, 2, 4).sum(0) - origin)) < 1e-10
    assert np.max(abs(mass * read.sum(1, keepdims=True) - mass)) < 1e-10

    def risk(y):
        return float(
            np.sum(
                mass * (1 + (y * y).sum(1, keepdims=True))
                - 2 * (joint * y).sum(1, keepdims=True)
            )
        )

    gain = float(np.sum(mass * (exact - prior) ** 2))
    current = gain - float(np.sum(mass * (read - exact) ** 2))
    assert 0 <= gain <= 0.75 + 1e-10 and abs(gain - risk(prior) + risk(exact)) < 1e-10
    assert abs(current - risk(prior) + risk(read)) < 1e-10
    return gain, current


def future(p, now, b, bit, models):
    mark = np.eye(4)[[0, 1, 2, 3, 3, 3, 3, 3, 3]].T
    z = p[None, None] * mark[None, :, :, None, None, None]
    z = z * np.stack([now, 1 - now])[:, None, None]
    origin = z.sum((2, 3, 4, 5))
    values = []
    history = list(b.last)
    for sign, obs in zip(
        [2 * int(bit) - 1, *models["signs"]], models["channels"], strict=True
    ):
        history.append(sign)
        seq = np.array(history[-3:][::-1])
        r = 0.16 + np.vstack(
            [
                b.scale * SIDES[:, None] * [1.0, -1.0],
                np.repeat(b.lag * np.r_[seq, -seq][:, None], 2, 1),
            ]
        )
        f = ((1 - r) / 2)[:, :, None, None]
        u = (1 - b.fade) * z + b.fade * MASS[:, None, None, None] * z.sum(
            2, keepdims=True
        )
        v = 0.9 * u + 0.05 * (u[..., GROUP[1], :] + u[..., GROUP[2], :])
        w = (1 - f) * v + f * v[..., ::-1]
        z = np.concatenate([w * obs, w * (1 - obs)], axis=0)
        values.append(gains(z, origin, mark))
    probs = z.sum((2, 3, 4, 5)).reshape(8, 2, 4).transpose(1, 2, 0)
    assert abs(probs.sum() - 1) < 1e-10
    assert np.max(abs(probs.sum(2) - origin)) < 1e-10
    total = probs.sum(2, keepdims=True)
    all_prob = probs.sum(1, keepdims=True)
    base = all_prob / np.maximum(1e-30, all_prob.sum(2, keepdims=True))
    spread = float((total * (probs / np.maximum(total, 1e-30) - base) ** 2).sum())

    return np.r_[np.mean(values, 0), spread]


def decide(b, ref, event, masks, pre, models, coin):
    tab = pre[2][:, 0, 0].sum(2)
    now = np.stack([tab, q.swap(tab, masks[0])])
    state = np.stack([invert(z) for z in b.v])
    assert np.max(abs(state - ref.p)) < 1e-10
    bits = event[3]
    per = np.array(
        [
            [future(state, now, b, v, {"signs": si, "channels": ch}) for v in bits[:2]]
            for si, ch in zip(models["signs"], models["channels"], strict=True)
        ]
    )
    gains = per.mean(0)
    best = q.rank(gains[:, 0])
    return {
        "memory": best,
        "spread": q.rank(gains[:, 2]),
        "realized": q.rank(gains[:, 1]),
        "least": q.rank(-gains[:, 0]),
        "lex": 0,
        "random": int(coin),
        "repeat": int(2 * int(bits[0]) - 1 != b.last[-1]),
        "proxy": choose(b, ref, bits, "memory", coin)[0],
    }, float(np.ptp(gains[:, 0]))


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
    gap = 0.0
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
            decisions, gap = decide(b, ref, event, masks, pre, models, rand[t])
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
    for name in ("spread", "realized", "least", "proxy", "repeat", "random", "lex"):
        routes[name] = (choices.get(name, 0) ^ choices.get("memory", 0), "memory")
    out, rows = score([(p[1], p[2]) for p in paths], routes)
    labels = schedule(seed, k)[3:23]
    ids = {
        key: evaluate(paths[idx][4][9:12], labels[9:12])
        for key, (idx, _) in routes.items()
        if key
        in ("memory", "spread", "realized", "least", "proxy", "repeat", "random", "lex")
    }
    out.update(
        eligible=int(bool(choices)),
        divergence=int(bool(choices) and choices["memory"] != choices["spread"]),
        gap=gap,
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
