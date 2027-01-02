"""Hold the target calendar route fixed and let confirmation depend on the mode."""

import json

import numpy as np
import rtm_repair_memodaydory_junipershoreauk as j
from rtm_repair_memodaydory_riverbeechjay import m
from rtm_repair_memodaydory_stonecragjay import a, e, g, query, r, t, u, v, w, z

SEEDS = range(264301001, 264301005)


class ReadOnly:
    @staticmethod
    def run(q, key):
        assert q.seconds in (21600, 43200)
        return z.Clock.run(q, (key[0], 0) if q.seconds == 43200 else key)


class Endpoint(v.Endpoint):
    def grade(self, answers):
        results = super().grade(answers)
        correct = [answers[i] for i in range(4) if all(results[i])]
        assert len(correct) == 1
        self.checked = correct[0]
        return results


def output_map(board):
    raw = [
        tuple(z.pair(q, 0)[i >> (1 - j) & 1] for j, q in enumerate(board.final))
        for i in range(4)
    ]
    out = sorted(set(raw))
    assert len(out) == 4
    return out, np.eye(8)[[out.index(pair) for pair in raw + raw]]


def pull(prior, event, choose):
    board, scout, service, bits, masked = event
    old = m.recover(board.history)
    x = m.decode(scout, service.first("same", True)) ^ int(old[scout.cell])
    tabs = g.menu(prior, board, scout.cell, x, masked)
    out, pool = output_map(board)
    i = int(choose(tabs, bits, pool))
    q = board.options[i]
    y = m.decode(q, service.second("same", i)) ^ int(old[q.cell])
    mat = tabs[i, y] / tabs[i, y].sum()
    return (
        board,
        service,
        i,
        mat,
        out,
        pool,
        bits[i],
        np.array([1, board.flag, x, y, *mat.ravel()]),
    )


def release(seed, block, k):
    links = a.wiring(seed)[0]
    cut = r.split(seed, block, k)
    rng = a.stream(seed, 71 + 2 * block, k)
    lag, orientation = int(rng.integers(3)), int(rng.integers(2))
    action = a.stream(seed, 72 + 2 * block, k)
    noon = a.stream(seed, 81 + block, k)
    rw, h, order, left, right, last, flip = [
        a.stream(seed, 20 + 8 * block + k, j) for j in range(7)
    ]
    mode = int(flip.integers(2))
    signs = []
    extra = a.stream(seed, 86 + block, k).random(24)
    for n in range(24):
        old, now = a.draw(rw, k % 2, links)
        past = z.Clock.observe(old, h, (2016, 2018))
        x, y, w, b, c, _ = order.permutation(6).tolist()
        scout = z.make(left, w, (2018, 2020), a.TRAIN, 0)
        p, q = action.integers(2, size=2).tolist()
        bits = (p, 1 - p, q)
        masked = (1, 1, 1 - (k // 2 % 2))
        options = tuple(
            g.option(right, cell, bit, u)
            for cell, bit, u in zip((b, b, c), bits, masked, strict=True)
        )
        style = int(noon.integers(2))
        final = tuple(query(last, j, style) for j in (x, y))
        keys = [(int(u), mode) for u in now]
        s = Endpoint(ReadOnly, None, keys, scout, options, final)
        yield a.Board(k % 2, past, options, final), scout, s, bits, masked
        selected = s.calls["same"][1][0]
        signs.append(bits[selected])
        if n + 1 == cut or (k >= 4 and n + 1 > cut and extra[n] < 0.4):
            orientation ^= 1
        assigned = orientation
        prob = 0.42 if n < lag else t.e.TRUE[assigned ^ signs[n - lag]]
        if flip.random() < prob:
            mode ^= 1


def sample(seed, block, k, counts):
    prior = z.law(counts[k % 2])
    return [
        pull(prior, event, lambda *_, n=n: (n + block) % 3)
        for n, event in enumerate(release(seed, block, k))
    ]


def collect(seed, block, k, counts, curves, choose):
    state = u.start()
    signs = []
    rows = []
    notes = []
    for event in release(seed, block, k):
        board, _, _, _, mask = event
        curve = curves[board.flag, 1 - mask[2]]

        def select(tabs, bits, pool, st=state, cv=curve):
            i, note = choose(st, signs, cv, tabs, bits, pool)
            notes.append(note)
            return i

        row = pull(z.law(counts[board.flag]), event, select)
        signs.append(row[6])
        if len(signs) < 24:
            state = u.step(state, row[3].sum(1), signs)
        rows.append(row)
    assert len(rows) == len(notes) == 24
    return rows, notes


def fit(seed):
    counts = u.m.train(seed, z.Clock)
    train = [sample(seed, b, k, counts) for b in range(4) for k in range(8)]
    return (
        counts,
        {k: w.pack_table(p) for k, p in e.prepare(train, counts).items()},
        e.d.c.calibrate(train),
    )


def verify(seed, k, params):
    targets = []

    def grade(items, *args):
        result = j.p.score(items, *args)
        for logs in items:
            truth = [row[1].checked for row, _, _ in logs]
            if not targets:
                targets.extend(truth)
            assert targets == truth
        assert result["diag"]["changed"] == 0
        return result

    return j.trial(seed, k, params, collect=collect, grade=grade)


def batch(seed):
    params = fit(seed)
    return [verify(seed, k, params) for k in range(8)]


def study(seeds):
    return {"version": a.version(), "batches": [batch(seed) for seed in seeds]}


if __name__ == "__main__":
    print(json.dumps(study(SEEDS), sort_keys=True, allow_nan=False))
