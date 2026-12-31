"""Revise a live memory across new observations and audit another independent key."""

import json
from copy import deepcopy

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

SEEDS = range(316701001, 316701009)


def public(row, mask, pack):
    return (
        (None, None, None, row[3].copy(), None, None, int(row[6])),
        np.array(mask, copy=True),
        (None, None, np.array(pack[2], copy=True)),
    )


def sealed(events):
    return tuple(
        (row[3].tobytes(), row[6], mask.tobytes(), pack[2].tobytes())
        for row, mask, pack in events
    )


class Store:
    def __init__(self, ar, coef, models):
        self.ar = deepcopy(ar)
        self.coef = deepcopy(coef)
        self.models = {k: models[k].copy() for k in ("memory", "joint")}
        self.log = []
        self.sent = []
        self.rebuilt = 0
        self.reset(self.ar, False)

    def weights(self):
        return (
            np.asarray(self.coef).tobytes(),
            *(w.tobytes() for w in self.models.values()),
            tuple((u.tobytes(), int(y), int(b)) for u, y, b in self.ar),
        )

    def reset(self, ar, certain):
        self.ref = Exact(initial(ar, self.coef, certain), ar, self.models["joint"])
        self.h = np.zeros((9, 4))
        self.y = np.zeros(4)

    def snap(self):
        return snapshot(self.ref, self.y, self.h)

    def update(self, info, mode="memory"):
        inputs, base, *_ = posterior(self.ref, *info)
        self.y, self.h = cell(inputs, self.h, self.models["memory"], mode)
        return self.y, base

    def send(self, info):
        self.log.append(public(*info))
        y, base = self.update(self.log[-1])
        self.sent.append(y.tobytes())
        return y, base

    def edit(self, source, certain):
        old = tuple(self.sent), sealed(self.log), self.weights()
        self.reset(deepcopy(source), certain)
        for info in self.log:
            self.update(info)
        self.rebuilt += len(self.log)
        assert old == (tuple(self.sent), sealed(self.log), self.weights())
        ref = replay(
            deepcopy(source),
            deepcopy(self.coef),
            deepcopy(self.models),
            certain,
            deepcopy(self.log),
        )
        assert self.snap() == ref[-1]


class Witness:
    def __init__(self, seed, k, coef, models):
        self.k = k
        self.events = release(
            seed, k, q.u.KINDS[0], False, x.truth(seed, k), seed, schedule(seed, k)
        )
        ar, _ = transfer(self.events, k % 2, [False] * 4)
        self.store = Store(ar, coef, models)
        self.before = self.store.weights()

    def visit(self):
        event = next(self.events)
        pre = prepare(event, x.law(self.k % 2))
        row, known = q.tools.observe(event, pre, 0)
        self.store.send((row, q.bits(event)[0], q.v.packet(row, known, pre[2])))
        assert self.store.weights() == self.before
        return self.store.snap(), sealed(self.store.log), tuple(self.store.sent)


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
    witness = Witness(seed + 70000, k, coef, models)
    control = Witness(seed + 70000, k, coef, models)
    live = Store(ar, coef, models)
    bits = Store(ar, coef, models)
    stores = {"primary": live, "other": witness.store}
    for name, w in live.models.items():
        for other in (witness.store, control.store, bits):
            assert not np.shares_memory(w, other.models[name])
        assert not np.shares_memory(
            witness.store.models[name], control.store.models[name]
        )
    checkpoints = 0
    error = nll = 0.0
    for t, event in enumerate(events):
        if t in (10, 13, 16):
            checkpoints += 1
            unaltered = (
                stores["other"].snap(),
                witness.store.weights(),
                sealed(witness.store.log),
            )
            clean = [(u, y ^ int(f), b) for (u, y, b), f in zip(ar, flips, strict=True)]
            source = ar if t == 13 else clean
            stores["primary"].edit(source, t != 13)
            bits.edit(source, False)
            if t == 13:
                assert live.snap() == bits.snap() == entries[-1][4]
            muted, pause = deepcopy(live), deepcopy(live)
            assert unaltered == (
                stores["other"].snap(),
                witness.store.weights(),
                sealed(witness.store.log),
            )
        assert witness.visit() == control.visit()
        for left, right in zip(
            witness.store.log[-1], control.store.log[-1], strict=True
        ):
            if isinstance(left, tuple):
                left, right = (
                    (left[3], right[3]) if len(left) == 7 else (left[2], right[2])
                )
            assert not np.shares_memory(left, right)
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
        info = (row, mask, pack)
        pred["live"], pred["checked"] = live.send(info)
        pred["bits"], _ = bits.send(info)
        if t < 10 or 13 <= t < 16:
            assert np.array_equal(pred["bits"], pred["live"])
        if t >= 10:
            pred["muted"], _ = muted.update(info, "blind")
            pred["pause"], _ = pause.update(info, "late")
        else:
            pred["muted"] = pred["pause"] = pred["live"]
        prev = hidden["memory"]
        for tag, (mode, weight) in cases.items():
            pred[tag], hidden[tag] = step(features, hidden[tag], models[weight], mode)
        y = pred["memory"]
        pred = {"memory": y, **pred}
        if t < 10 or 13 <= t < 16:
            assert live.snap() == bits.snap() == snapshot(ref, y, hidden["memory"])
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
    out["distance"] = distances
    out["edits"] = [checkpoints, len(witness.store.sent), live.rebuilt]
    out["segments"] = {
        key: q.a.summary(rows[start:end], tuple(entries[0][3]))
        for key, start, end in (("repair", 10, 13), ("undo", 13, 16), ("redo", 16, 20))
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
