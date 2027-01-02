"""Repeated prospective selection under fading, ideal and response criteria."""

import json

import numpy as np
from rtm_repair_memodaydory_evenwoodlark import future
from rtm_repair_memodaydory_ravenhaylark import (
    Adjust,
    Exact,
    Mix,
    a,
    choose,
    classify,
    damage,
    evaluate,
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
from rtm_repair_memodaydory_ravenhaylark import (
    train as fit_bank,
)

SEEDS = range(313101001, 313101009)


def train(first, coef, n=8):
    models, curves = fit_bank(first, coef, n)
    for name in ("signs", "channels"):
        models[name] = models[name][:4]
    return models, curves


def decide(b, ref, event, masks, pre, models, coin, tag):
    bits = event[3]
    if tag == "proxy":
        return choose(b, ref, bits, "memory", coin)[0], 0
    if tag == "random":
        return int(coin), 0
    if tag == "lex":
        return 0, 0
    if tag == "repeat":
        return int(2 * int(bits[0]) - 1 != b.last[-1]), 0
    assert tag in ("memory", "ideal", "spread", "least")
    n = len(models["signs"])
    tab = pre[2][:, 0, 0].sum(2)
    now = np.stack([tab, q.swap(tab, masks[0])])
    state = np.stack([invert(z) for z in b.v])
    assert np.max(abs(state - ref.p)) < 1e-10
    bits = event[3]
    per = np.array(
        [
            [future(state, now, b, v, {"signs": si, "channels": ch}) for v in bits[:2]]
            for si, ch in zip(models["signs"][:n], models["channels"][:n], strict=True)
        ]
    )
    gains = per.mean(0)[:, {"ideal": 0, "memory": 1, "least": 1, "spread": 2}[tag]]

    return q.rank(-gains if tag == "least" else gains), 2 * n


def collect(seed, k, kind, interrupt, coef, flips, models, tag, rand):
    pattern = schedule(seed, k)
    events = release(seed, k, kind, interrupt, x.truth(seed, k), seed, pattern)
    ar, logs = transfer(events, k % 2, flips)
    p = initial(ar, coef)
    bank = {
        tag: Mix(p, ar, models["memory"], tag)
        for tag in ("memory", "erase", "reset", "readout")
    }
    if tag != "memory":
        bank = {"memory": bank["memory"]}
    else:
        bank["adjust"] = Adjust(p, ar, models["adjust"], "adjust")
    decisions = np.zeros(3, dtype=int)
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
        if t < 17 and dup and i == 0:
            assert np.array_equal(pred[0], pred[1]) and event[3][0] != event[3][1]
            i, calls = decide(b, ref, event, masks, pre, models, rand[t], tag)
            decisions += [1, i, calls]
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
    return ar, logs, entries, error, prob, decisions, nll


def run(seed, k, kind, interrupt, coef, flips, models):
    tags = ("memory", "ideal", "spread", "least", "lex", "repeat", "proxy", "random")
    rand = a.stream(seed, 144, k).integers(2, size=20)
    paths = [
        collect(seed, k, kind, interrupt, coef, flips, models, tag, rand)
        for tag in tags
    ]
    ar, _, entries, _, prob, _, nll = paths[0]
    routes = {name: (0, name) for name in entries[0][3]}
    diverged = []
    for j, tag in enumerate(tags[1:], 1):
        routes[tag] = (j, "memory")
        for u, v in zip(entries, paths[j][2], strict=True):
            if u[0][2] != v[0][2]:
                assert {u[0][2], v[0][2]} == {0, 1}
                diverged.append(1)
                break
            assert u[4] == v[4]
        else:
            diverged.append(0)
    out, _ = score([(r[1], r[2]) for r in paths], routes)
    labels = schedule(seed, k)[3:23]

    out["policies"] = {
        name: evaluate(paths[j][4][1:], labels[1:]) for j, name in enumerate(tags)
    }
    out["usage"] = {name: paths[j][5].tolist() for j, name in enumerate(tags)}
    out["diverged"] = diverged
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
