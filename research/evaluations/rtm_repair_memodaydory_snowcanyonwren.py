"""Remove or reverse only the association between hypothesis and mode once."""

import json

import numpy as np
from rtm_repair_memodaydory_willowcoastrobin import (
    GROUP,
    MASS,
    SIDES,
    Exact,
    Joint,
    Mix,
    a,
    classify,
    d,
    damage,
    evaluate,
    initial,
    m,
    moments,
    prepare,
    q,
    read,
    release,
    replay,
    schedule,
    score,
    train,
    transfer,
    transition,
    variant,
    votes,
    x,
)

SEEDS = range(308101001, 308101009)


def project(z):
    left = z.sum(3, keepdims=True)
    right = z.sum(0, keepdims=True)
    total = right.sum(3, keepdims=True)
    p = left * (right / np.where(total > 0, total, 1.0))
    delta = z - p
    eta = min(
        1.0,
        float(np.min(np.divide(p, abs(delta), out=np.ones_like(z), where=delta != 0))),
    )
    return p, delta, eta


def permute(z):
    return 0.9 * z + 0.05 * (z[:, :, GROUP[1]] + z[:, :, GROUP[2]])


def shock(state, row, mask, pack, bank):
    mass = state.p * d.like(row, mask)[None]
    z = mass / mass.sum()
    p, delta, eta = project(z)
    signs = np.array([2 * int(row[6]) - 1, *state.history[-1:-3:-1]])
    rho = 0.16 + np.vstack(
        [
            state.scale * SIDES[:, None] * [1.0, -1.0],
            np.repeat(state.lag * np.r_[signs, -signs][:, None], 2, 1),
        ]
    )

    def next_state(v):
        u = permute(
            (1 - state.fade) * v + state.fade * MASS[:, None, None, None] * v.sum(0)
        )
        f = (1 - rho[:, :, None, None]) / 2
        return (1 - f) * u + f * u[..., ::-1]

    base = next_state(z)
    mid = next_state(p)
    error = 0.0
    for name, t in (("cut", 0.0), ("plus", eta), ("minus", -eta)):
        v = p + t * delta
        assert v.min() >= -1e-14
        error = max(
            error,
            float(abs(v.sum(0) - z.sum(0)).max()),
            float(abs(v.sum(3) - z.sum(3)).max()),
            float(abs(read(v.sum(0), mask, pack) - read(z.sum(0), mask, pack)).max()),
        )
        bank[name].p = next_state(v)
        bank[name].history = state.history + [2 * int(row[6]) - 1]
    plus, minus = [bank[name].p for name in ("plus", "minus")]
    expected = (
        eta
        * (1 - state.fade)
        * (rho[:, :, None] * np.diff(permute(delta), axis=3)[..., 0]).sum(0)
    )
    change = (plus - minus).sum(0)
    error = max(
        error,
        float(abs(plus + minus - 2 * mid).max()),
        float(abs(change[..., 1] - expected).max()),
        float(abs(change.sum(-1)).max()),
    )
    assert error < 1e-10
    return base, {
        "eta": eta,
        "tv": abs(delta).sum() / 2,
        "contrast": abs(change).sum() / 2,
        "check": error,
    }


def run(seed, k, kind, interrupt, coef, flips, models, assign=schedule):
    pattern = assign(seed, k)
    events = release(seed, k, kind, interrupt, x.truth(seed, k), seed, pattern)
    ar, logs = transfer(events, k % 2, flips)
    p = initial(ar, coef)
    bank = {
        tag: Mix(p, ar, models["memory"], tag)
        for tag in ("memory", "erase", "reset", "readout")
    }
    bank["lag"] = Joint(p, ar, models["lag"], "memory")
    b = bank["memory"]
    fixed = moments(p)
    ref = Exact(p, ar, models["memory"])
    alt = {tag: Exact(p, ar, models["memory"]) for tag in ("cut", "plus", "minus")}
    entries = []
    prob = []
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
        if t == 8:
            base, note = shock(ref, row, mask, pack, alt)
        pred["direct"] = ref.see(row, mask, pack)
        y = pred["memory"]
        if t == 8:
            assert abs(base - ref.p).max() < 1e-10
        for name, reader in alt.items():
            pred[name] = reader.see(row, mask, pack) if t > 8 else y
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
    out, _rows = score([(logs, entries)], {k: (0, k) for k in entries[0][3]})
    labels = pattern[3:23]
    out.update(
        shock=note,
        early=q.a.summary(_rows[9:12], tuple(entries[0][3])),
        late=q.a.summary(_rows[12:], tuple(entries[0][3])),
    )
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
