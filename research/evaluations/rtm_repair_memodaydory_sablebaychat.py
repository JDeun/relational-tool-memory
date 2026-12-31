"""Update persistence by how well the previous scores forecast the next reply."""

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
    d,
    damage,
    design,
    encode,
    evaluate,
    initial,
    m,
    moments,
    posterior,
    prepare,
    q,
    release,
    schedule,
    score,
    snapshot,
    train,
    transfer,
    transition,
    variant,
    variants,
    votes,
    x,
)

SEEDS = range(320301001, 320301009)


def level(s):
    return 0 if s <= -0.01 else 2 if s >= 0.01 else 1


def controlled(features, h, w, credit):
    f, _, post, _ = features
    prior = post - f[:, 3]
    tilt = np.exp(h @ w[72:])
    inc = float(np.log((post @ tilt) / (prior @ tilt)))
    credit = 0.75 * credit + inc
    index = level(credit)
    y, view = cell(features, h, w, "memory")
    raw = f @ w[:32].reshape(8, 4) + h @ w[32:48].reshape(4, 4)
    return y, np.tanh(raw), view, credit, index


def apply_gate(features, h, w, running, mode):
    y, neutral, view, s, index = controlled(features, h, w, running)
    scale = {"memory": index, "contrary": 2 - index, "half": 1}[mode]
    return y, neutral + 0.5 * scale * (view - neutral), s, scale


def recover(ar, coef, models, certain, entries):
    ref = Exact(initial(ar, coef, certain), ar, models["joint"])
    h = np.zeros((9, 4))
    result = []
    s = 0.0
    for row, mask, pack, *_ in entries:
        f = posterior(ref, row, mask, pack)[0]
        y, h, s, i = apply_gate(f, h, models["memory"], s, "memory")
        result.append(snapshot(ref, y, h) + (s, i))
    return result


def tensor_run(batch, w):
    h = w.new_zeros((len(batch[0][0]), 9, 4))
    acc = w.new_zeros(len(h))
    results = []
    for f, r, p, c in batch:
        tilt = (h @ w[72:]).exp()
        inc = (p * tilt).sum(1).log() - ((p - f[:, :, 3]) * tilt).sum(1).log()
        acc = 0.75 * acc + inc
        k = (acc >= 0.01).int() + (acc > -0.01).int()
        raw = f @ w[:32].view(8, 4) + h @ w[32:48].view(4, 4)
        view = (raw + (1 + h) * (r @ w[48:72].view(6, 4))).tanh()
        alpha = (view @ w[72:]).exp() * p
        y = ((alpha / alpha.sum(1, keepdim=True))[:, :, None] * c).sum(1)
        h = raw.tanh() * (1 - 0.5 * k[:, None, None]) + view * (0.5 * k[:, None, None])
        results.append((y[0].numpy(), h[0].numpy(), float(acc[0]), int(k[0])))
    return results


def duplicate(p, ar, entries, models):
    v = np.zeros((1, 24, 41))
    v[0, :, 40] = [2 * int(row[2]) - 1 for row in ar] + [
        2 * int(e[0][6]) - 1 for e in entries
    ]
    obs, masks, tabs = zip(
        *[(d.like(row, mask), mask, pack[2]) for row, mask, pack, *_ in entries],
        strict=True,
    )
    tensor = lambda t: torch.from_numpy(np.stack(t)[None])
    data = (
        torch.from_numpy(p[None]),
        torch.from_numpy(v),
        None,
        tensor(obs),
        tensor(masks).bool(),
        tensor(tabs),
        None,
        None,
        None,
    )
    batch = design(data, models["joint"])

    error = 0.0
    for e, (y, h, s, k) in zip(
        entries, tensor_run(batch, torch.from_numpy(models["memory"])), strict=True
    ):
        error = max(
            error,
            float(abs(e[3]["memory"] - y).max()),
            float(abs(np.frombuffer(e[4][2]).reshape(9, 4) - h).max()),
            abs(e[4][-2] - s),
        )
        assert e[4][-1] == k and q.rank(y) == q.rank(e[3]["memory"])
        e[3]["direct"] = y
    assert error < 1e-10
    return error


def run(
    seed,
    k,
    kind,
    interrupt,
    coef,
    flips,
    models,
    assign=schedule,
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
    cases["always"] = cases.pop("memory")
    gate = ("memory", "contrary", "half")
    credits = {key: 0.0 for key in gate}
    choices = []
    hidden = {key: np.zeros((9, 4)) for key in (*cases, *gate)}
    entries = []
    prob = []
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
        features, pred["joint"], evidence, _z, _old = posterior(
            ref, row, mask, pack, encode
        )
        hidden["memory"]
        for tag, (mode, weight) in cases.items():
            pred[tag], hidden[tag] = cell(features, hidden[tag], models[weight], mode)
        for key in gate:
            pred[key], hidden[key], credits[key], idx = apply_gate(
                features, hidden[key], models["memory"], credits[key], key
            )
            if key == "memory":
                choices.append(idx)
        y = pred["memory"]
        pred = {"memory": y, **pred}
        if t == 0:
            assert np.array_equal(y, pred["nostore"])
        distances.append(
            [float(abs(y - pred[key]).max()) for key in ("nostore", "off", "joint")]
        )
        prob.append(ref.belief)
        nll -= float(np.log(evidence))
        entries.append(
            (
                row,
                mask,
                pack,
                pred,
                snapshot(ref, y, hidden["memory"]) + (credits["memory"], choices[-1]),
            )
        )
    error = max(error, duplicate(p, ar, entries, models))
    out, rows = score([(logs, entries)], {key: (0, key) for key in entries[0][3]})
    out["levels"] = choices
    out["later"] = q.a.summary(rows[1:], tuple(entries[0][3]))
    out["posthalf"] = q.a.summary(rows[10:], tuple(entries[0][3]))
    labels = pattern[3:23]
    clean = [(u, y ^ int(f), b) for (u, y, b), f in zip(ar, flips, strict=True)]
    before = [e[4] for e in entries]
    good = recover(clean, coef, models, True, entries)
    assert before == recover(ar, coef, models, False, entries) and good == recover(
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
