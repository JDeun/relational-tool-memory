"""Disentangle persistent switches from episodes of temporarily uninformative transitions."""

import json

import numpy as np
import torch
from rtm_repair_memodaydory_goldcliffchat import Blend
from rtm_repair_memodaydory_harbormossjay import (
    Exact,
    Mix,
    Original,
    dataset,
    mixture_loss,
    replay,
    train,
)
from rtm_repair_memodaydory_violetbrooklark import shift
from rtm_repair_memodaydory_willowcoastrobin import (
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
    schedule,
    score,
    transfer,
    transition,
    variant,
    votes,
    x,
)

SEEDS = range(310701001, 310701009)


def cuts(seed, k, interrupt, labels):
    if interrupt:
        start = int(a.stream(seed, 127, k).integers(4, 13)) - 4
        assert np.all(labels == labels[0])
        return {
            "noise": slice(start, start + 4),
            "recover": slice(start + 9, start + 12),
            "endNoise": slice(-4, None),
        }
    start = int(np.flatnonzero(labels != labels[0])[0])
    return {"change": slice(start, start + 4), "endChange": slice(-4, None)}


def run(seed, k, kind, interrupt, coef, flips, models, assign=schedule):
    pattern = assign(seed, k) if interrupt else shift(seed, k)
    events = release(seed, k, kind, interrupt, x.truth(seed, k), seed, pattern)
    ar, logs = transfer(events, k % 2, flips)
    p = initial(ar, coef)
    bank = {"memory": Mix(p, ar, models["memory"], "memory")}
    for key in ("cut", "joint", "adjust", "preserve"):
        bank[key] = Original(p, ar, models[key], key)
    bank["coupled"] = Exact(p, ar, models["coupled"], "coupled")
    bank["tied"] = Exact(p, ar, models["tied"], "tied")
    for tag in ("nofade", "nokeep"):
        bank[tag] = Exact(p, ar, models["memory"], tag)
    bank["external"] = Blend(p, ar, models["external"])
    trace = []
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
        assert abs(b.k - ref.k) < 1e-10
        assert (
            ref.p.min() >= -1e-12
            and abs(ref.p.sum() - 1) < 1e-10
            and abs(b.rate - ref.rate) < 1e-10
        )
        trace.append([b.k, b.rate])
        prob.append(b.belief)
        nll -= float(np.log(b.evidence))
        entries.append((row, mask, pack, pred, b.snap(y)))
    out, _rows = score([(logs, entries)], {k: (0, k) for k in entries[0][3]})
    labels = pattern[3:23]
    out["epochs"] = {
        tag: q.a.summary(_rows[cut], tuple(entries[0][3]))
        for tag, cut in cuts(seed, k, interrupt, labels).items()
    }
    data = dataset(p, ar, entries)
    target = data[-1].numpy()[0]
    check = {}
    for mode, w in models.items():
        y = np.stack([r[3][mode] for r in entries])
        check[mode] = abs(
            float(((y - target) ** 2).sum(1).mean())
            - mixture_loss(data, torch.from_numpy(w), mode).item()
        )
    assert max(check.values()) < 1e-10
    out["alignment"] = max(check.values())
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
        retain=trace,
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
