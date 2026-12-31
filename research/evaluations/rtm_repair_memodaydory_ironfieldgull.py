"""An answer equivariant neural router with a matched ordered baseline."""

import json

import numpy as np
import torch
from rtm_repair_memodaydory_riverfirtern import (
    Adjust,
    Blend,
    Exact,
    a,
    cell,
    classify,
    damage,
    duplicate,
    evaluate,
    initial,
    m,
    moments,
    posterior,
    prepare,
    q,
    release,
    replay,
    samples,
    schedule,
    score,
    sequence,
    snapshot,
    transfer,
    transition,
    variant,
    variants,
    votes,
    x,
)
from rtm_repair_memodaydory_riverfirtern import (
    design as raw,
)
from rtm_repair_memodaydory_riverfirtern import (
    encode as ordered,
)
from rtm_repair_memodaydory_riverfirtern import (
    train as fit,
)

SEEDS = range(316501001, 316501009)


def design(data, w):
    result = []
    for f, r, p, cond in raw(data, w):
        base = f[..., 4:]
        delta = cond - base
        g = torch.stack(
            [
                (base * delta).sum(-1),
                delta.abs().sum(-1) * 0.5,
                delta.square().sum(-1),
                delta.pow(3).sum(-1),
            ],
            -1,
        )
        features = torch.cat([f[..., :4], base.sort().values], -1)
        result.append(
            (
                features,
                torch.cat([r[..., :2], g / (0.0001 + g.square()).sqrt()], -1),
                p,
                cond,
            )
        )
    return result


def encode(z, old, mass, tab, mask):
    f, r, p, cond = ordered(z, old, mass, tab, mask)
    base = f[:, 4:]
    delta = cond - base
    g = np.column_stack(
        [
            np.sum(base * delta, 1),
            np.sum(abs(delta), 1) * 0.5,
            np.sum(delta**2, 1),
            np.sum(delta**3, 1),
        ]
    )
    return (
        np.column_stack([f[:, :4], np.sort(base, 1)]),
        np.column_stack([r[:, :2], g / np.hypot(0.01, g)]),
        p,
        cond,
    )


@torch.enable_grad()
def train(first, coef, n=8):
    models, curves = fit(first, coef, n, make=design)
    data = samples(first, coef, n)
    features = raw(data, models["joint"])
    w = (
        0.2 * torch.sin(1.7 * torch.arange(1, 77, dtype=torch.float64))
    ).requires_grad_()
    opt = torch.optim.Adam([w], lr=0.03)
    curves["named"] = []
    for _ in range(24):
        opt.zero_grad()
        loss = (sequence(features, w, "memory") - data[-1]).square().sum(-1).mean()
        curves["named"].append(loss.item())
        loss.backward()
        opt.step()
    models["named"] = w.detach().numpy().copy()
    return models, curves


def run(
    seed,
    k,
    kind,
    interrupt,
    coef,
    flips,
    models,
    assign=schedule,
    encoder=encode,
    step=cell,
    make=design,
    seq=sequence,
):
    pattern = assign(seed, k)
    events = release(seed, k, kind, interrupt, x.truth(seed, k), seed, pattern)
    ar, logs = transfer(events, k % 2, flips)
    p = initial(ar, coef)
    bank = {tag: Adjust(p, ar, models[tag], tag) for tag in ("cut", "adjust")}
    bank["external"] = Blend(p, ar, models["external"])
    ref = Exact(p, ar, models["joint"])
    fixed = moments(p)
    cases = variants()
    hidden = {key: np.zeros((9, 4)) for key in cases}
    entries = []
    prob = []
    named = np.zeros((9, 4))
    distances = []
    error = nll = 0.0
    for t, event in enumerate(events):
        pre = prepare(event, x.law(k % 2))
        masks = q.bits(event)
        pred, _ = votes(fixed, masks, pre)
        i = q.rank(pred.max(2).sum(1))
        row, known = q.tools.observe(event, pre, i)
        mask = masks[i]
        pack = q.v.packet(row, known, pre[2])
        pred = {tag: g.see(row, mask, pack) for tag, g in bank.items()}
        pred["fixed"], fixed, _, _ = transition(fixed, row, mask, pack)
        features, pred["joint"], evidence, z, old = posterior(
            ref, row, mask, pack, encoder
        )
        ordered_input = ordered(z, old, evidence, pack[2], mask)
        pred["named"], named = step(ordered_input, named, models["named"], "memory")
        prev = hidden["memory"]
        for tag, (mode, weight) in cases.items():
            pred[tag], hidden[tag] = step(features, hidden[tag], models[weight], mode)
        y = pred["memory"]
        pred = {"memory": y, **pred}
        if t == 0:
            assert np.array_equal(y, pred["nostore"])
        distances.append(
            [float(abs(y - pred[key]).max()) for key in ("nostore", "off", "joint")]
        )
        cols = np.array([2, 0, 3, 1])
        shuffled = encoder(z, old, evidence, np.asarray(pack[2])[:, cols], mask)
        check, h = step(shuffled, prev, models["memory"], "memory")
        error = max(
            error,
            float(abs(y[cols] - check).max()),
            float(abs(hidden["memory"] - h).max()),
        )
        ids = np.arange(8, -1, -1)
        rev = np.asarray(pack[2]).reshape(10, 2, 4)[:, ::-1].reshape(20, 4)
        twin = encoder(z[ids, ..., ::-1], old[ids], evidence, rev, mask)
        check, h = step(twin, prev[ids], models["memory"], "memory")
        error = max(
            error,
            float(abs(y - check).max()),
            float(abs(hidden["memory"][ids] - h).max()),
        )
        assert error < 1e-10 and abs(y.sum() - 1) < 1e-10 and y.min() > -1e-10
        prob.append(ref.belief)
        nll -= float(np.log(evidence))
        entries.append((row, mask, pack, pred, snapshot(ref, y, hidden["memory"])))
    error = max(error, duplicate(p, ar, entries, models, make, seq))
    out, rows = score([(logs, entries)], {key: (0, key) for key in entries[0][3]})
    out["distance"] = distances
    out["posthalf"] = q.a.summary(rows[10:], tuple(entries[0][3]))
    labels = pattern[3:23]
    clean = [(u, y ^ int(f), b) for (u, y, b), f in zip(ar, flips, strict=True)]
    before = [e[4] for e in entries]
    good = replay(clean, coef, models, True, entries, encoder, step)
    assert before == replay(
        ar, coef, models, False, entries, encoder, step
    ) and good == replay(clean, coef, models, True, entries, encoder, step)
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
