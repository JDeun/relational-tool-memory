"""Correct one event in an editable relation ledger and compare with full recomputation."""

import json

import numpy as np
import rtm_repair_memodaydory_salmonjay as m
import torch

g = m.g
r = m.r
SEEDS = range(63201001, 63201003)


class Ledger:
    def __init__(self, x, y):
        self.rows = x @ g.CODES
        self.orig = g.ID[y @ g.CODES]
        self.codes = self.orig.copy()
        self.counts = r.counts(x, y)
        self.versions = np.zeros(len(y), int)
        self.seen = set()

    def edit(self, event, code, version, source):
        if source in self.seen or version <= self.versions[event]:
            return False
        self.seen.add(source)
        tag = self.rows[event]
        old = self.codes[event]
        self.counts[tag, old] -= 1
        self.counts[tag, code] += 1
        self.codes[event] = code
        self.versions[event] = version
        return True


def order(ledger, axes):
    bank = ledger.counts[ledger.rows] - np.eye(8, dtype=int)[ledger.codes]
    p = r.decode(r.freq(bank), axes)
    pos = (np.arange(len(bank)), ledger.codes)
    neg = (pos[0], ledger.codes ^ 1)

    def sequence(z):
        prob = z[pos] / (z[pos] + z[neg])
        return prob.round(12).argsort(kind="stable")

    return sequence(p), sequence(bank + 0.5), np.arange(len(bank))


def inspect(seq, record, source):
    for n, i in enumerate(seq, 1):
        raw = source(i)
        if record.codes[i] != raw:
            return int(i), int(raw), n
    raise AssertionError("unconfirmed edit")


def state(system, bank, query):
    net, pack, axes, _, params = system
    feed = m.write(pack, bank, axes)
    h = m.h.hidden(net, feed, params["middle"], "middle", (1, 1))
    w = torch.softmax(h @ params["middle"][2] + params["middle"][3], 1).numpy()
    direct = r.decode(r.freq(bank), axes)
    x, z, bits = query

    def decide(p):
        q = p[x @ g.CODES]
        mask = (g.c.LIFE[None, :, :2] == bits[:, None]).all(-1)
        return np.stack(
            [
                g.decide(np.einsum("nl,nlk->nk", a, z[:, :, 0].sum(2)))
                for a in (q, g.norm(q * mask))
            ]
        )

    return bank.copy(), h.numpy(), w, direct, decide(w), decide(direct)


def equal(x, y):
    return all(
        a.shape == b.shape and a.dtype == b.dtype and a.tobytes() == b.tobytes()
        for a, b in zip(x, y, strict=True)
    )


def score(a, b, label):
    truth = np.column_stack((g.c.BITS[label], label))
    good = a == truth
    hit = b == truth
    return np.stack(
        [u.sum(1) for u in (a != b, good, hit, hit & ~good, good & ~hit)], 1
    )


def case(system, rng, e):
    x, y = m.history(rng, 64, e % 2)
    report = y.copy()
    report[rng.integers(64), 2] ^= 1
    ledger = Ledger(x, report)

    def source(i):
        return g.ID[y[i] @ g.CODES]

    routes = [inspect(seq, ledger, source) for seq in order(ledger, system[2])]
    ix, code, _ = routes[0]
    (signals, z), (read, label) = m.panel(rng, 11 + e // 2, e % 2, 16)
    query = signals, z, g.c.READ[read, :2]

    def snap():
        return state(system, ledger.counts, query)

    before = snap()
    assert ledger.edit(ix, code, 1, "checked")
    after = snap()
    assert equal(after, state(system, r.counts(x, y), query))
    assert np.count_nonzero(before[0] != after[0]) == 2
    assert not ledger.edit(ix, ledger.orig[ix], 2, "checked")
    assert ledger.edit(ix, ledger.orig[ix], 2, "undo")
    assert equal(before, snap())
    assert not ledger.edit(ix, code, 1, "obsolete")
    assert equal(before, snap())
    assert ledger.edit(ix, code, 3, "redo")
    assert equal(after, snap())
    diff = np.any(before[1] != after[1], axis=1)
    assert not diff[np.arange(8) != ledger.rows[ix]].any()
    return {
        "cost": [row[2] for row in routes],
        "affected": int(diff.sum()),
        "effects": np.stack(
            [score(before[j], after[j], label) for j in (4, 5)]
        ).tolist(),
    }


def trial(seed):
    rng = np.random.default_rng(seed)
    system, _ = m.fit(seed, rng, ("middle",))
    return [case(system, rng, e) for e in range(4) for _ in range(8)]


def study(seeds=SEEDS):
    torch.set_num_threads(1)
    return [trial(i) for i in seeds]


if __name__ == "__main__":
    print(json.dumps(study(), sort_keys=True, allow_nan=False))
