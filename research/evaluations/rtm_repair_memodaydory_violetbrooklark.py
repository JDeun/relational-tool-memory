"""Study the first and last four responses after an unknown change of cause."""

import json

import numpy as np
from rtm_repair_memodaydory_willowcoastrobin import (
    Exact,
    Joint,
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
from rtm_repair_memodaydory_willowcoastrobin import (
    train as fit_models,
)

SEEDS = range(306501001, 306501009)


def shift(seed, k):
    pattern = schedule(seed, k)
    change = int(a.stream(seed, 143, k).integers(5, 15))
    pattern[3 + change :] = (
        pattern[0] + int(a.stream(seed, 142, k).integers(1, 4))
    ) % 4
    return pattern


def train(first, coef, n=8):
    return fit_models(first, coef, n, assign=shift)


def run(seed, k, kind, interrupt, coef, flips, models, assign=shift):
    pattern = assign(seed, k)
    events = release(seed, k, kind, interrupt, x.truth(seed, k), seed, pattern)
    ar, logs = transfer(events, k % 2, flips)
    p = initial(ar, coef)
    bank = {
        tag: Mix(p, ar, models["memory"], tag)
        for tag in ("memory", "erase", "reset", "readout")
    }
    bank["lag"] = Joint(p, ar, models["lag"], "memory")
    tracks = {tag: [] for tag in ("memory", "steady", "quick")}
    for tag, value in (("steady", 0.0), ("quick", 0.4)):
        bank[tag] = Mix(p, ar, models["memory"], "memory")
        bank[tag].fade = value
    b = bank["memory"]
    fixed = moments(p)
    ref = Exact(p, ar, models["memory"])
    entries = []
    prob = []
    error = nll = 0.0
    for event in events:
        pre = prepare(event, x.law(k % 2))
        masks = q.bits(event)
        pred, _ = votes(fixed, masks, pre)
        i = q.rank(pred.max(2).sum(1))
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
        for tag, track in tracks.items():
            track.append(bank[tag].belief)
        nll -= float(np.log(b.evidence))
        entries.append((row, mask, pack, pred, b.snap(y)))
    out, _rows = score([(logs, entries)], {k: (0, k) for k in entries[0][3]})
    labels = pattern[3:23]
    cut = int(np.flatnonzero(labels != labels[0])[0])
    assert 5 <= cut <= 14 and np.all(labels[cut:] == labels[-1])
    for key, window in (("early", slice(cut, cut + 4)), ("late", slice(-4, None))):
        for tag, probs in tracks.items():
            out[key + tag] = evaluate(probs[window], labels[window])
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
