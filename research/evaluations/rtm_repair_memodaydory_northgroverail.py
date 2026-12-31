"""Public-history correlation sparsity with explicit primary and matching reference."""

import json

import numpy as np
from rtm_repair_memodaydory_blueheathfinch import (
    a,
    classify,
    compress,
    damage,
    expand,
    h,
    invert,
    limits,
    m,
    predict,
    q,
    score,
    transfer,
    transition,
    variant,
    visible,
    x,
)
from rtm_repair_memodaydory_pineheronchat import answer, init, prepare

SEEDS = range(302701001, 302701009)
ARMS = ("memory", "mass", "random", "sum", "small")


class Bank:
    def __init__(self, tag, v, rng=None):
        self.tag = tag
        self.rng = rng
        self.save(v)

    def save(self, v):
        self.state = compress(v, 31)
        if self.tag in ("small", "sum"):
            self.keep = np.empty(0, dtype=np.uint8)
        elif self.tag == "random":
            self.keep = self.rng.choice(10, size=2, replace=False).astype(np.uint8)
        else:
            key = v[0] if self.tag == "mass" else abs(v[3] - v[0] * self.state[30])
            self.keep = np.argsort(-key, kind="stable")[:2].astype(np.uint8)
        self.saved = v[3, self.keep].copy()

    def load(self):
        if self.tag == "small":
            return expand(self.state)
        top = self.state[:30].reshape(3, 10)
        low, high = limits(top)
        low[self.keep] = self.saved
        high[self.keep] = self.saved
        target = self.state[-1]
        assert low.sum() - 1e-10 <= target <= high.sum() + 1e-10
        lo = -1.0
        hi = 1.0
        for _ in range(45):
            rate = (lo + hi) / 2
            v = np.clip(rate * top[0], low, high)
            err = v.sum() - target
            if abs(err) < 1e-14:
                break
            if err < 0:
                lo = rate
            else:
                hi = rate
        full = np.vstack((top, v))
        assert abs(err) < 1e-10 and invert(full).min() > -1e-10
        return full

    def record(self, y):
        return (
            self.state.tobytes(),
            self.keep.tobytes(),
            self.saved.tobytes(),
            y.tobytes(),
        )


def restore(ar, coef, history, certain):
    b = Bank("memory", expand(init(ar, coef, 40, certain)))
    records = []
    for row, mask, pack, _, _ in history:
        y, post, _, _ = transition(b.load(), row, mask, pack)
        b.save(post)
        records.append(b.record(y))
    return records


def run(seed, k, kind, interrupt, coef, flips):
    events = h.release(seed, k, kind, interrupt, x.truth(seed, k), seed)
    ar, logs = transfer(events, k % 2, flips)
    full = expand(init(ar, coef, 40))
    banks = [
        Bank(tag, full, a.stream(seed, 140, k) if tag == "random" else None)
        for tag in ARMS
    ]
    stats = np.zeros((5, 4))
    entries = []
    error = 0.0
    for event in events:
        pre = prepare(event, x.law(k % 2))
        masks = q.bits(event)
        i = q.rank(predict(full, masks, pre).max(2).sum(1))
        row, known = q.tools.observe(event, pre, i)
        mask = masks[i]
        pack = q.v.packet(row, known, pre[2])
        ref, nxt, _, _ = transition(full, row, mask, pack)
        pred = {}
        for j, b in enumerate(banks):
            v = b.load()
            y, z, _, _ = transition(v, row, mask, pack)
            b.save(z)
            pred[b.tag] = y
            if j == 0:
                alt = answer(predict(v, masks, pre), row)
                pred["direct"] = alt
                error = max(error, float(np.max(abs(alt - y))))
                assert error < 1e-10 and q.rank(alt) == q.rank(y)
            stats[j, 0] += np.sum(abs(visible(v, mask) - visible(full, mask))) / 2
            stats[j, 1] += np.sum(abs(y - ref)) / 2
            stats[j, 2] += int(q.rank(y) != q.rank(ref))
            stats[j, 3] += np.sum(abs(v[3] - full[3]))
        full = nxt
        pred["fixed"] = ref
        entries.append((row, mask, pack, pred, banks[0].record(pred["memory"])))
    routes = {key: (0, key) for key in ("memory", "direct", "fixed", *ARMS[1:])}
    out, rows = score([(logs, entries)], routes)
    for j, name in enumerate(ARMS):
        assert stats[j, 2] == sum(line[2][name] != line[2]["fixed"] for line in rows)
    clean = [(u, y ^ int(f), b) for (u, y, b), f in zip(ar, flips, strict=True)]
    before = [e[4] for e in entries]
    good = restore(clean, coef, entries, True)
    assert before == restore(ar, coef, entries, False) and good == restore(
        clean, coef, entries, True
    )
    changes = sum(
        q.rank(np.frombuffer(u[-1])) != q.rank(np.frombuffer(v[-1]))
        for u, v in zip(before, good, strict=True)
    )
    out.update(
        kind=kind,
        interrupt=interrupt,
        corrupt=any(flips),
        damage=classify(flips),
        error=error,
        revised=changes,
        tv=stats.tolist(),
    )
    return out


def study(seeds):
    first = seeds[0]
    fit = m.fit(first + 50000)
    batches = [
        [
            run(
                first + i,
                k,
                q.u.KINDS[(i + k) % 4],
                (i + k) % 8 >= 4,
                fit[1],
                damage(first + i, k, variant(first, k, i)),
            )
            for k in range(8)
        ]
        for i in range(8)
    ]
    return {
        "version": a.version(),
        "batches": batches,
        "fit": [v.tolist() for v in fit],
    }


if __name__ == "__main__":
    print(json.dumps(study(SEEDS), sort_keys=True, allow_nan=False))
