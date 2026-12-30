"""One hidden repartition, integer before/after states, and an exhaustive control."""

import json
from math import prod

import numpy as np
import rtm_repair_memodaydory_orchardcoastjay as b
from rtm_repair_memodaydory_orchardcoastjay import a

SEEDS = range(249101001, 249101005)
CUTS = range(6, 19)
SCALE = 2 * 9 * len(CUTS)
ARMS = ("memory", "direct", "long", "recent", "solo", "old", "erase", "opposite")


def split(seed, block, k):
    return int(a.stream(seed, 4, block).integers(6, 19, size=8)[k])


def release(seed, block, k):
    links = a.wiring(seed)[0].copy()
    cut = split(seed, block, k)
    u, v = a.stream(seed, 5, block).integers(3, size=(8, 2))[k].tolist()
    flag = k % 2
    rw0, rw1, r0, r1, order, ra, rb, rfinal = [
        a.stream(seed, 20 + 8 * block + k, j) for j in range(8)
    ]
    for i in range(a.N):
        if i == cut and k // 4:
            links[u], links[v + 3] = links[v + 3], links[u]
        old0, now0 = a.draw(rw0, flag, links)
        old1, now1 = a.draw(rw1, flag, links)
        if k // 2 % 2:
            now1 = old1 ^ old0 ^ now0
        history0 = a.observe(old0, r0, (2016, 2018))
        history1 = a.observe(old1, r1, (2016, 2018))
        x, y, z, *other = order.permutation(6).tolist()
        scout = a.make(ra, z, True, (2018, 2020), a.TRAIN)
        options = tuple(a.make(rb, j, True, (2018, 2020), a.TRAIN) for j in other)
        final = tuple(a.make(rfinal, j, True, (2020, 2026), a.TEST) for j in (x, y))
        first = a.run(scout, now0[z])
        obs = z, int(a.decode(scout, first) ^ a.recover(history0)[z])
        yield (
            a.Board(flag, history1, options, final),
            obs,
            a.Service(now1, options, final),
        )


def multiply(x, y):
    return [v * w for v, w in zip(x, y, strict=True)]


def unfold(prior, rows):
    # Enumerate the original and replacement pairs at every cut. Same scale for all paths.
    n = len(rows)
    stable = [v * prod(r[i] for r in rows) for i, v in enumerate(prior)]
    result = [SCALE * v for v in stable[:10]] + [117 * v for v in stable[10:]]
    for cut in CUTS:
        if n < cut:
            for i in range(10, 20):
                result[i] += 9 * stable[i]
        else:
            head = [prior[i] * prod(r[i] for r in rows[:cut]) for i in range(10, 20)]
            for j in range(10):
                tail = prod(r[10 + j] for r in rows[cut:])
                result[10 + j] += sum(head[i] for i in range(10) if i != j) * tail
    return result


class Filter:
    def __init__(self, law, prior):
        self.law = law
        self.prior = prior
        self.events = []
        self.rows = []
        self.base = prior[:]
        self.moved = [0] * 10

    @property
    def w(self):
        remaining = SCALE - 9 * sum(len(self.rows) >= t for t in CUTS)
        return [SCALE * x for x in self.base[:10]] + [
            remaining * x + y for x, y in zip(self.base[10:], self.moved, strict=True)
        ]

    def observe(self, event):
        row = b.evidence(self.law, event)
        assert min(row) > 0 and len(set(row[:10])) == 1
        self.events.append(event)
        self.rows.append(row)
        self.base = multiply(self.base, row)
        self.moved = multiply(self.moved, row[10:])
        if len(self.rows) in CUTS:
            total = sum(self.base[10:])
            self.moved = [
                v + total - w for v, w in zip(self.moved, self.base[10:], strict=True)
            ]

    def direct(self):
        return unfold(self.prior, [b.evidence(self.law, e) for e in self.events])

    def revise(self, index, event):
        events = self.events[:]
        events[index] = event
        self.__init__(self.law, self.prior)
        for e in events:
            self.observe(e)

    def state(self):
        return self.base[:], self.moved[:], self.w, self.events[:], self.rows[:]

    def audit(self, index, read):
        first = self.events[index]
        other = first[0], (first[1][0], 1 - first[1][1])
        initial = self.state(), read(self)
        states = []
        for event in (other, first, other, first):
            self.revise(index, event)
            assert self.w == self.direct()
            states.append((self.state(), read(self)))
        assert initial == states[1] == states[3] and states[0] == states[2]
        return int(states[0][1] != initial[1])


def receipt(board, old, obs, index, value):
    q = board.options[index]
    bit = int(a.actual(board, old, q, value))
    assert bit in (0, 1)
    return obs, (q.cell, bit)


def predict(board, w, matrix):
    return a.answers(board, int(b.contract(w, matrix).argmax()))


def summarize(rows, arms, cut):
    assert len(rows) == 24
    row = a.summary(rows, arms)
    row["early"] = a.summary(rows[cut : cut + 4], arms)
    row["late"] = a.summary(rows[cut + 4 :], arms)
    row["post"] = a.summary(rows[cut:], arms)
    return row


def fixed(seed, k, counts):
    book = Filter(*b.estimate(counts[k % 2]))
    pending = []
    for board, obs, service in release(seed, 4, k):
        old = a.recover(board.history)
        main = b.project(book.law, board, obs, old)
        alt = b.expand(book.law, board, obs, old)
        np.testing.assert_array_equal(main, alt)
        direct = book.direct()
        assert book.w == direct
        value = service.ask("fixed", 0)
        event = receipt(board, old, obs, 0, value)
        bit = event[1][1]
        mat = main[0, :, bit]
        w = {
            "memory": book.w,
            "direct": direct,
            "long": book.base,
            "recent": b.posterior([1] * 20, book.events[-5:], book.law),
            "solo": book.prior[:10] + [0] * 10,
        }
        outputs = {
            n: predict(board, v, alt[0, :, bit] if n == "direct" else mat)
            for n, v in w.items()
        }
        outputs.update(
            old=a.answers(board, a.select_code(board, old)),
            erase=a.answers(board, 0),
            opposite=a.answers(board, a.select_code(board, old, True)),
        )
        assert outputs["memory"] == outputs["direct"]
        changes = checks = 0
        if len(book.events) in (6, 12, 18):
            changes = book.audit(
                len(book.events) // 2,
                lambda state, board=board, mat=mat: predict(board, state.w, mat),
            )
            checks = 1
        book.observe(event)
        assert book.rows[-1] == mat.sum(1).tolist()
        diag = {
            "revision": checks,
            "restored": changes,
            "signal": int(2 * sum(book.moved) > sum(book.w)),
        }
        pending.append((service, outputs, {n: 0 for n in ARMS}, diag))
    assert book.w == book.direct()
    rows = b.grade(pending)
    return summarize(rows, ARMS, split(seed, 4, k))


def batch(seed):
    counts = a.train(seed)
    return [fixed(seed, k, counts) for k in range(8)]


def study(seeds):
    return {"version": a.version(), "batches": [batch(seed) for seed in seeds]}


if __name__ == "__main__":
    print(json.dumps(study(SEEDS), sort_keys=True, allow_nan=False))
