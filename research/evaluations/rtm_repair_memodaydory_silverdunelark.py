"""Allocate two live checks, then predict a held pair. No label is fed back within a stream."""

import json
from fractions import Fraction
from itertools import combinations

import numpy as np
import rtm_repair_memodaydory_dawnmeadowrobin as d
from rtm_repair_memodaydory_dawnmeadowrobin import a, b, c, r

SEEDS = range(250101001, 250101005)
ARMS = ("memory", "direct", "split", "restart", "fixed", "old", "erase", "opposite")


class Endpoint:
    def __init__(self, codec, source, target, scout, options, final):
        self._source = source
        self._target = target
        self.codec = codec
        self.scout = scout
        self.options = options
        self.final = final
        self.calls = {}
        self.done = False

    def first(self, name, same):
        assert name not in self.calls and not self.done
        route = self._target if same else self._source
        out = self.codec.run(self.scout, route[self.scout.cell])
        self.calls[name] = [out]
        return out

    def second(self, name, i):
        assert len(self.calls[name]) == 1 and not self.done
        q = self.options[i]
        out = self.codec.run(q, self._target[q.cell])
        self.calls[name].append((i, out))
        return out

    def grade(self, answers):
        assert (
            not self.done
            and self.calls
            and all(len(z) == 2 for z in self.calls.values())
        )
        self.done = True
        target = tuple(self.codec.run(q, self._target[q.cell]) for q in self.final)
        return {
            name: [int(x == y) for x, y in zip(v, target, strict=True)]
            for name, v in answers.items()
        }


def release(seed, block, k, codec=a):
    links = a.wiring(seed)[0].copy()
    cut = r.split(seed, block, k)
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
        h0 = codec.observe(old0, r0, (2016, 2018))
        h1 = codec.observe(old1, r1, (2016, 2018))
        x, y, z, *other = order.permutation(6).tolist()
        q = codec.make(ra, z, True, (2018, 2020), a.TRAIN)
        choices = tuple(codec.make(rb, j, True, (2018, 2020), a.TRAIN) for j in other)
        final = (
            tuple(codec.make(rfinal, j, False, (2020, 2026), a.TEST) for j in (x, y))
            if codec is not a
            else tuple(a.make(rfinal, j, True, (2020, 2026), a.TEST) for j in (x, y))
        )
        board = a.Board(flag, h1, choices, final)
        yield board, h0, q, Endpoint(codec, now0, now1, q, choices, final)


def init(count, same=True):
    law, prior = c.sharpen(count)
    if same:
        prior[:10] = [0] * 10
    return r.Filter(law, prior)


def decide(w, table):
    values = b.totals(w, table)
    return max(range(3), key=lambda i: sum(max(v) for v in values[i]))


def read(book, board, obs, index, bit, old):
    table = b.expand(book.law, board, obs, old)
    w = book.direct()
    return decide(w, table), r.predict(board, w, table[index, :, bit])


def step(name, book, board, h0, scout, service):
    same = name != "split"
    old = a.recover(board.history)
    past = old if same else a.recover(h0)
    first = service.first(name, same)
    obs = scout.cell, int(a.decode(scout, first) ^ past[scout.cell])
    table = b.project(book.law, board, obs, old)
    weight = c.both(book)
    index = 0 if name == "fixed" else decide(weight, table)
    event = r.receipt(board, old, obs, index, service.second(name, index))
    bit = event[1][1]
    mat = table[index, :, bit]
    out = r.predict(board, weight, mat)
    diag = {}
    if name == "memory":
        audit_i, audit_out = read(book, board, obs, index, bit, old)
        assert (audit_i, audit_out) == (index, out)
        test = len(book.events) in (6, 12, 18)

        def check(f):
            return read(f, board, obs, index, bit, old)

        changed = book.audit(len(book.events) // 2, check) if test else 0
        diag = {"restored": changed, "revision": int(test), "adaptive": int(index != 0)}
    if name == "split":
        d.components(book, True)
        np.testing.assert_array_equal(table, b.expand(book.law, board, obs, old))
    book.observe(event)
    assert book.rows[-1] == mat.sum(1).tolist()
    return out, index, diag, (audit_i, audit_out) if name == "memory" else None


def finish(pending, arms, cut):
    rows = [(s.grade(out), ids, out, diag) for s, out, ids, diag in pending]
    return r.summarize(rows, arms, cut)


def validate(seed, k, counts):
    count = counts[k % 2]
    books = {arm: init(count, arm != "split") for arm in ("memory", "split", "fixed")}
    pending = []
    for board, h0, scout, s in release(seed, 4, k):
        outputs, ids, diag = {}, {}, {}
        books["restart"] = init(count)
        for name, book in books.items():
            outputs[name], ids[name], q, external = step(
                name, book, board, h0, scout, s
            )
            diag.update(q)
            if external is not None:
                ids["direct"], outputs["direct"] = external
        old = a.recover(board.history)
        outputs.update(
            old=a.answers(board, a.select_code(board, old)),
            erase=a.answers(board, 0),
            opposite=a.answers(board, a.select_code(board, old, True)),
        )
        for arm in ARMS:
            ids.setdefault(arm, ids["memory"])
        pending.append((s, outputs, ids, diag))
    return finish(pending, ARMS, r.split(seed, 4, k))


def bound(hidden):
    # Exact risk for a *single* high-risk assignment. The first reply precedes the choice.
    prior = [9] + [1] * 9 if hidden else [18] + [0] * 9
    joint = 0
    for x, y in combinations(range(6), 2):
        for z in set(range(6)) - {x, y}:
            values = []
            for j in sorted(set(range(6)) - {x, y, z}):
                table = np.zeros((2, 2, 4), int)
                for group, w in zip(b.GROUPS, prior, strict=True):
                    for mask, m in [(0, 4), (63, 4), (group, 13), (63 - group, 13)] + [
                        (1 << i, 1) for i in range(6)
                    ]:
                        t = a.BITS[mask]
                        table[t[z], t[j], 2 * t[x] + t[y]] += m * w
                assert table.sum() == 720
                values.append(table.max(-1).sum(-1))
            joint += int(np.max(values, 0).sum())
    return str(Fraction(joint, 60 * 720))


def batch(seed):
    counts = a.train(seed)
    return [validate(seed, k, counts) for k in range(8)]


def study(seeds):
    return {
        "version": a.version(),
        "bounds": [bound(v) for v in (False, True)],
        "batches": [batch(seed) for seed in seeds],
    }


if __name__ == "__main__":
    print(json.dumps(study(SEEDS), sort_keys=True, allow_nan=False))
