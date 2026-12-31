"""Signed error boxes for a single missing relation and crossed write interventions."""

import json

import numpy as np
from rtm_repair_memodaydory_riverfirtern import (
    Adjust,
    Blend,
    Exact,
    a,
    cell,
    classify,
    damage,
    design,
    duplicate,
    encode,
    evaluate,
    initial,
    m,
    moments,
    posterior,
    prepare,
    q,
    release,
    replay,
    schedule,
    score,
    sequence,
    snapshot,
    train,
    transfer,
    transition,
    variant,
    variants,
    votes,
    x,
)

SEEDS = range(320101001, 320101009)
TURNS = (4, 8, 12)


def advance(e, r, w):
    shift = r @ w[48:72].reshape(6, 4)
    matrix = w[32:48].reshape(4, 4)[None] + shift[:, :, None] * np.eye(4)
    radius = np.einsum("ij,ijk->ik", e, abs(matrix))
    return 2 * np.tanh(radius / 2)


PAD = 5e-14


def propagate(features, prev, now, w, low, high):
    f, r, _, _ = features
    W = w[32:48].reshape(4, 4)
    shift = r @ w[48:72].reshape(6, 4)
    a = f @ w[:32].reshape(8, 4) + prev @ W + (1 + prev) * shift
    matrix = W[None] + shift[:, :, None] * np.eye(4)
    terms = matrix * low[:, :, None]
    other = matrix * high[:, :, None]
    lo = np.minimum(terms, other).sum(1) - PAD
    hi = np.maximum(terms, other).sum(1) + PAD
    return np.tanh(a + lo) - now - PAD, np.tanh(a + hi) - now + PAD


def margin(cond, mass, top, lo, hi):
    delta = cond[:, [top]] - cond - 1e-12
    factors = np.where(delta >= 0, np.exp(lo[:, None]), np.exp(hi[:, None]))
    return float(np.delete((mass[:, None] * delta * factors).sum(0), top).min())


def certify(features, h, o, y, low, high):
    _, _, p, cond = features
    logits = h @ o
    mass = p * np.exp(logits - logits.max())
    mass = mass / mass.sum()
    a, b = low * o, high * o
    lo = np.minimum(a, b).sum(1) - PAD
    hi = np.maximum(a, b).sum(1) + PAD
    top = q.rank(y)
    score = margin(cond, mass, top, lo, hi)
    return score, lo, hi


def probe(features, prev, now, w, y, t, states, pred, checks):
    gap = float(np.diff(np.sort(y)[-2:])[0])
    for at in TURNS:
        key = f"drop{at + 1}"
        if t < at:
            pred[key] = y
            continue
        if t == at:
            yp, h = cell(features, prev, w, "late")
            assert np.array_equal(yp, y)
            d = h - now
            states[at] = (h, abs(d), np.minimum(d, 0) - PAD, np.maximum(d, 0) + PAD)
            pred[key] = yp
            continue
        old, e, low, high = states[at]
        low, high = propagate(features, prev, now, w, low, high)
        floor, lo, hi = certify(features, now, w[72:], y, low, high)
        bound = advance(e, features[1], w)
        limit = float(np.tanh(np.max(bound @ abs(w[72:])) / 2))
        safe = int(gap > 2 * limit + 1e-12)
        new = int(floor > 1e-12)
        yp, h = cell(features, old, w, "memory")
        delta = h - now
        assert (low <= delta).all() and (delta <= high).all()
        assert (lo <= delta @ w[72:]).all() and (delta @ w[72:] <= hi).all()
        actual = float(np.max(abs(y - yp)))
        assert np.max(abs(delta) - bound) < 1e-12 and actual <= limit + 1e-12
        diff = int(q.rank(y) != q.rank(yp))
        assert not ((safe or new) and diff)
        checks[key].append([safe, new, diff, actual, limit, gap, floor])
        states[at] = (h, bound, low, high)
        pred[key] = yp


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
    states = {}
    checks = {f"drop{u + 1}": [] for u in TURNS}
    hidden = {key: np.zeros((9, 4)) for key in cases}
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
        features, pred["joint"], evidence, z, old = posterior(
            ref, row, mask, pack, encoder
        )
        prev = hidden["memory"]
        for tag, (mode, weight) in cases.items():
            pred[tag], hidden[tag] = step(features, hidden[tag], models[weight], mode)
        y = pred["memory"]
        probe(
            features,
            prev,
            hidden["memory"],
            models["memory"],
            y,
            t,
            states,
            pred,
            checks,
        )
        pred = {"memory": y, **pred}
        if t == 0:
            assert np.array_equal(y, pred["nostore"])
        distances.append(
            [float(abs(y - pred[key]).max()) for key in ("nostore", "off", "joint")]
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
    out["later"] = q.a.summary(rows[1:], tuple(entries[0][3]))
    out["distance"] = distances
    out["bounds"] = checks
    out["posthalf"] = q.a.summary(rows[10:], tuple(entries[0][3]))
    labels = pattern[3:23]
    clean = [(u, y ^ int(f), b) for (u, y, b), f in zip(ar, flips, strict=True)]
    before = [e[4] for e in entries]
    good = replay(clean, coef, models, True, entries, encoder, step)
    assert before == replay(
        ar, coef, models, False, entries, encoder, step
    ) and good == replay(clean, coef, models, True, entries)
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
