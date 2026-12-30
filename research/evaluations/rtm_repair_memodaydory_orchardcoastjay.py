"""Infer co-deployment and a partition from selected public clock returns."""

import json
from itertools import combinations
from math import prod

import numpy as np
import rtm_repair_memodaydory_birchfenwren as a

SEEDS = range(248301001, 248301005)
GROUPS = [1 + sum(1 << i for i in pair) for pair in combinations(range(1, 6), 2)]
ARMS = (
    "memory",
    "direct",
    "fixed",
    "independent",
    "shared",
    "uniform",
    "old",
    "erase",
    "opposite",
)


def estimate(count):
    hist = count - 1
    degree = a.BITS.sum(1)
    freq = [1 + int(hist[degree == k].sum()) for k in (0, 1, 3, 6)]
    full, single, triple, all_change = freq
    law = np.zeros((10, 64), int)
    law[:, 0] = 6 * full
    law[:, 63] = 6 * all_change
    law[:, degree == 1] = single
    for j, h in enumerate(GROUPS):
        law[j, [h, 63 - h]] = 3 * triple
    assert np.all(law.sum(1) == 6 * sum(freq))
    assert np.all(law @ a.BITS == 6 * all_change + single + 3 * triple)
    chosen = int(np.argmax([hist[h] + hist[63 - h] for h in GROUPS]))
    weights = [11 if i == chosen else 1 for i in range(10)]
    return law, weights * 2


def release(seed, k, stage, n=a.N):
    rw0, rw1, r0, r1, order, ra, rb, rfinal = [
        a.stream(seed, stage + k, j) for j in range(8)
    ]
    flag = k % 2
    links = a.wiring(seed)[k // 4]
    for _ in range(n):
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
        board = a.Board(flag, history1, options, final)
        obs = (z, int(a.decode(scout, first) ^ a.recover(history0)[z]))
        yield board, obs, a.Service(now1, options, final)


def partition(seed, k):
    mask = sum(1 << int(c) for c in a.wiring(seed)[k // 4][:3])
    return GROUPS.index(mask if mask % 2 else 63 - mask)


def kernel(law, obs):
    cell, flip = obs
    valid = (a.BITS[:, cell] == flip).astype(int)
    return np.vstack([(law @ valid)[:, None] * law, law * valid * law.sum(1)[:, None]])


def evidence(law, event):
    (z, x), (u, y) = event
    first = law @ np.asarray(a.BITS[:, z] == x, int)
    second = law @ np.asarray(a.BITS[:, u] == y, int)
    both = law @ np.asarray((a.BITS[:, z] == x) & (a.BITS[:, u] == y), int)
    return np.r_[first * second, both * law.sum(1)].tolist()


def posterior(prior, events, law):
    history = [evidence(law, ev) for ev in events]
    return [w * prod(row[j] for row in history) for j, w in enumerate(prior)]


def project(law, board, obs, old):
    k = kernel(law, obs)
    code = a.codes(board, old)
    out = []
    for q in board.options:
        assert a.delta(q)
        route = 4 * a.BITS[:, q.cell] + code
        out.append(k @ np.eye(8, dtype=int)[route])
    return np.stack(out).reshape(len(out), 20, 2, 4)


def contract(w, table):
    return np.asarray(w, dtype=object) @ table


def totals(post, options):
    return [np.stack([contract(post, t[:, y]) for y in range(2)]) for t in options]


def expand(law, board, obs, old):
    z, x = obs
    # Independent enumeration by grouping masks for each terminal answer.
    targets = [q.cell for q in board.final]
    label = np.array(
        [
            2 * (((i >> targets[0]) & 1) ^ old[targets[0]])
            + (((i >> targets[1]) & 1) ^ old[targets[1]])
            for i in range(64)
        ]
    )
    accepted = a.BITS[:, z] == x
    first = law[:, accepted].sum(1)
    out = np.zeros((len(board.options), 20, 2, 4), int)
    for i, q in enumerate(board.options):
        for bit in (0, 1):
            for j in range(4):
                select = (a.BITS[:, q.cell] == bit) & (label == j)
                out[i, :10, bit, j] = first * law[:, select].sum(1)
                out[i, 10:, bit, j] = law.sum(1) * law[:, accepted & select].sum(1)
    return out


class Ledger:
    def __init__(self, law, prior):
        self.law = law
        self.prior = prior
        self.w = prior[:]
        self.records = []

    def write(self, event, counts):
        assert all(x > 0 for x in counts)
        self.w = [u * v for u, v in zip(self.w, counts, strict=True)]
        self.records.append((event, counts))

    def revise(self, index, event):
        prev = self.records[index][1]
        new = evidence(self.law, event)
        assert all(v > 0 and u % v == 0 for u, v in zip(self.w, prev, strict=True))
        self.w = [u // v * z for u, v, z in zip(self.w, prev, new, strict=True)]
        self.records[index] = (event, new)

    def verify(self):
        assert self.w == posterior(self.prior, [x[0] for x in self.records], self.law)

    def audit(self, select):
        first = self.records[0][0]
        other = (first[0], (first[1][0], 1 - first[1][1]))
        initial = (self.w[:], select(self.w))
        out = []
        for event in (other, first, other, first):
            self.revise(0, event)
            self.verify()
            out.append((self.w[:], select(self.w)))
        assert out[0] == out[2] and initial == out[1] == out[3]
        return int(out[0][1] != initial[1])


def group_stats(weights, start, true_index, shared):
    selected = max(range(10), key=lambda j: weights[j] + weights[j + 10])
    before = max(range(10), key=lambda j: start[j])
    connected = int(sum(weights[10:]) > sum(weights[:10]))
    return {
        "stream": 1,
        "detected": connected,
        "link": int(connected == int(shared)),
        "meaningful": int(shared),
        "found": int(shared and selected == true_index),
        "original": int(shared and before == true_index),
    }


def step(board, obs, service, book):
    old = a.recover(board.history)
    raw = project(book.law, board, obs, old)
    reference = expand(book.law, board, obs, old)
    np.testing.assert_array_equal(raw, reference)
    book.verify()
    i = 0
    observed = service.ask("path", i)
    q = board.options[i]
    y = int(a.actual(board, old, q, observed))
    assert y in (0, 1)
    now = raw[i, :, y]
    prior = book.prior
    direct = posterior(prior, [r[0] for r in book.records], book.law)
    w = {
        "memory": book.w,
        "direct": direct,
        "fixed": prior,
        "independent": prior[:10] + 10 * [0],
        "shared": 10 * [0] + prior[10:],
        "uniform": posterior([1] * 20, [r[0] for r in book.records], book.law),
    }
    outputs = {}
    for key, belief in w.items():
        table = reference[i, :, y] if key == "direct" else now
        out = contract(belief, table)
        outputs[key] = a.answers(board, int(out.argmax()))
    outputs["old"] = a.answers(board, a.select_code(board, old))
    outputs["erase"] = a.answers(board, 0)
    outputs["opposite"] = a.answers(board, a.select_code(board, old, True))
    assert outputs["direct"] == outputs["memory"]
    diag = {"revision": 0, "restored": 0}
    if len(book.records) in (6, 12, 18):

        def decision(state):
            return a.answers(board, int(contract(state, now).argmax()))

        diag = {"revision": 1, "restored": book.audit(decision)}
    event = obs, (q.cell, y)
    book.write(event, now.sum(1).tolist())
    book.verify()
    return outputs, {key: i for key in outputs}, diag


def grade(pending):
    data = []
    for service, outputs, choices, diagnostic in pending:
        # All paths shared one actual second probe. Execute each target once.
        assert not service.done and len(service.receipts) == 1
        service.done = True
        target = tuple(a.run(q, service._rule[q.cell]) for q in service.final)
        truth = {
            n: [int(x == y) for x, y in zip(v, target, strict=True)]
            for n, v in outputs.items()
        }
        data.append((truth, choices, outputs, diagnostic))
    return data


def stream(seed, k, counts, n=a.N):
    law, prior = estimate(counts[k % 2])
    book = Ledger(law, prior)
    pending = []
    for board, obs, service in release(seed, k, 20, n):
        pending.append((service, *step(board, obs, service, book)))
    row = a.summary(grade(pending), ARMS)
    row["diag"].update(group_stats(book.w, prior, partition(seed, k), k // 2 % 2))
    return row


def batch(seed):
    counts = a.train(seed)
    return [stream(seed, k, counts) for k in range(8)]


def study(seeds):
    return {"version": a.version(), "batches": [batch(seed) for seed in seeds]}


if __name__ == "__main__":
    print(json.dumps(study(SEEDS), sort_keys=True, allow_nan=False))
