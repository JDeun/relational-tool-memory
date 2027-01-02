"""Compare the next observed likelihood under direct and neural hypothesis weights."""

import json
from copy import copy

import numpy as np
import torch
from rtm_repair_memodaydory_riverfirtern import (
    GROUP,
    MASS,
    SIDES,
    Adjust,
    Blend,
    Exact,
    a,
    cell,
    classify,
    d,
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

SEEDS = range(317101001, 317101009)


def advance(old, ratio):
    return 0.8 * old + (0.0 if abs(ratio - 1) < 1e-12 else float(np.log(ratio)))


class Trust:
    def __init__(self, p, ar, models):
        self.ref = Exact(p, ar, models["joint"])
        self.w = models["memory"]
        self.preview = self.ref.p.copy()
        self.h = {
            k: np.zeros((9, 4)) for k in ("always", "memory", "opposite", "partial")
        }
        self.total = 0.0

    def see(self, row, mask, pack):
        previous = copy(self.ref)
        previous.history = list(self.ref.history)
        args, _y, z, *_ = posterior(self.ref, row, mask, pack)
        ratio = (self.preview * d.like(row, mask)[None]).sum() / z
        self.total = advance(self.total, ratio)
        active = self.total > 0.0
        pred = {}
        for tag in self.h:
            enabled = (
                True
                if tag == "always"
                else (not active if tag == "opposite" else active)
            )
            mode = (
                "blind" if not enabled else ("late" if tag == "partial" else "memory")
            )
            pred[tag], self.h[tag] = cell(args, self.h[tag], self.w, mode)
        weights = np.exp(self.h["always"] @ self.w[72:])
        previous.p = previous.p * weights[:, None, None, None]
        previous.p /= previous.p.sum()
        previous.see(row, mask, pack)
        self.preview = previous.p
        snap = snapshot(self.ref, pred["memory"], self.h["memory"]) + (
            self.total,
            self.preview.tobytes(),
            self.h["always"].tobytes(),
        )
        return pred, snap


def replay(ar, coef, models, certain, entries, *unused):
    b = Trust(initial(ar, coef, certain), ar, models)
    return [b.see(*e[:3])[1] for e in entries]


def independent(p, ar, entries, models):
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

    w = torch.from_numpy(models["memory"])
    trace = []
    sequence(batch, w, "memory", trace)
    mass = torch.from_numpy(MASS)[None, :, None, None, None]
    state = data[0][:, None] * mass
    alt = state
    alpha, lag, fade = torch.from_numpy(models["joint"]).sigmoid() * w.new_tensor(
        [0.8, 0.8, 0.5]
    )
    total = err = 0.0
    gated = []
    scores = []
    for t, (f, r, now, cond) in enumerate(batch):
        obs = data[3][:, t, None]
        total = advance(total, float((alt * obs).sum() / (state * obs).sum()))
        scores.append(total)
        gated.append((f, r if total > 0 else 0 * r, now, cond))
        hist = data[1][:, t + 2 : t + 5, 40].flip(-1)
        a = alpha * w.new_tensor(SIDES)[None, :, None] * w.new_tensor([1.0, -1.0])
        l = lag * torch.cat([hist, -hist], 1)
        rho = 0.16 + torch.cat([a, l[..., None].expand(-1, -1, 2)], 1)[..., None, None]

        def move(z, coef=rho):
            u = (1 - fade) * z + fade * z.sum(1, keepdim=True) * mass
            v = 0.9 * u + 0.05 * (u[:, :, :, GROUP[1]] + u[:, :, :, GROUP[2]])
            return ((1 + coef) * v + (1 - coef) * v.flip(-1)) * 0.5

        z = state * obs
        state = move(z / z.sum())
        weighted = (
            z * (torch.from_numpy(trace[t]) @ w[72:]).exp()[..., None, None, None]
        )
        alt = move(weighted / weighted.sum())
        snap = entries[t][4]
        assert (total > 0) == (snap[4] > 0)
        err = max(
            err,
            abs(total - snap[4]),
            float(abs(alt.numpy().ravel() - np.frombuffer(snap[5])).max()),
        )
    history = []
    predicted = sequence(gated, w, "memory", history)[0].numpy()
    for i, e in enumerate(entries):
        err = max(
            err,
            float(abs(predicted[i] - e[3]["memory"]).max()),
            float(abs(history[i].ravel() - np.frombuffer(e[4][2])).max()),
        )
        assert q.rank(predicted[i]) == q.rank(e[3]["memory"])
        e[3]["direct"] = predicted[i]
    assert err < 1e-10
    return err, scores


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
    monitor = Trust(p, ar, models)
    updated = []
    for row, mask, pack, pred, _ in entries:
        other, snap = monitor.see(row, mask, pack)
        assert np.array_equal(other["always"], pred["memory"])
        pred.update(other)
        updated.append((row, mask, pack, pred, snap))
    entries = updated
    check, scores = independent(p, ar, entries, models)
    error = max(error, check)
    out, rows = score([(logs, entries)], {key: (0, key) for key in entries[0][3]})
    out["distance"] = distances
    out["evidence"] = scores
    flags = np.array(scores) > 0
    back = (
        np.r_[False, flags[1:] & ~flags[:-1]]
        & np.r_[False, np.maximum.accumulate(flags[:-1])]
    )
    out["blocks"] = {
        k: q.a.summary(
            [v for v, use in zip(rows, bits, strict=True) if use], tuple(entries[0][3])
        )
        if bits.any()
        else None
        for k, bits in (("trusted", flags), ("ignored", ~flags), ("back", back))
    }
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
