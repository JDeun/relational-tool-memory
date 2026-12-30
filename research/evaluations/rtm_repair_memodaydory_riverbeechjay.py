"""Live opposite-direction interventions with identical immediate channels."""

import json
from datetime import datetime
from zoneinfo import ZoneInfo

import numpy as np
import rtm_repair_memodaydory_pinecoveauk as f
from rtm_repair_memodaydory_pinecoveauk import a, m, r, t, v, z

SEEDS = range(254101001, 254101005)
ARMS = ("memory", "direct", "analytic", "reverse", "now", "plain")


def option(rng, cell, bit, masked):
    for _ in range(128):
        name = a.TRAIN[int(rng.integers(len(a.TRAIN)))]
        days = a.windows(name, int(rng.integers(2018, 2020)))[1]
        d = days[int(rng.integers(len(days)))]
        midnight = datetime(d.year, d.month, d.day, tzinfo=ZoneInfo(name))
        offset = (midnight + 2 * a.DAY).utcoffset() - midnight.utcoffset()
        if offset.total_seconds() != 0 and int(offset.total_seconds() > 0) == bit:
            return m.Call(cell, midnight + int(masked) * a.DAY, 21600)
    raise ValueError("no calendar transition")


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
    for n in range(24):
        old, now = a.draw(rw, k % 2, links)
        past = z.Clock.observe(old, h, (2016, 2018))
        x, y, w, b, c, _ = order.permutation(6).tolist()
        scout = z.make(left, w, (2018, 2020), a.TRAIN, 0)
        p, q = action.integers(2, size=2).tolist()
        bits = (p, 1 - p, q)
        masked = (1, 1, 1 - (k // 2 % 2))
        options = tuple(
            option(right, cell, bit, u)
            for cell, bit, u in zip((b, b, c), bits, masked, strict=True)
        )
        restricted = bool(noon.integers(2))
        final = tuple(f.query(last, j, restricted) for j in (x, y))
        keys = [(int(u), mode) for u in now]
        s = v.Endpoint(z.Clock, None, keys, scout, options, final)
        yield a.Board(k % 2, past, options, final), scout, s, bits, masked
        selected = s.calls["same"][1][0]
        signs.append(bits[selected])
        assigned = orientation ^ int(k >= 4 and n + 1 >= cut)
        prob = 0.42 if n < lag else t.e.TRUE[assigned ^ signs[n - lag]]
        if flip.random() < prob:
            mode ^= 1


def menu(prior, board, cell, x, masked):
    old = m.recover(board.history)
    mass = prior * (a.BITS[:, cell] == x)
    label = sum(
        (a.BITS[:, q.cell] ^ old[q.cell]) << (1 - j) for j, q in enumerate(board.final)
    )
    tabs = np.zeros((3, 2, 2, 4))
    for i, q in enumerate(board.options):
        for mode in (0, 1):
            np.add.at(
                tabs[i, :, mode, :],
                (a.BITS[:, q.cell] ^ (mode * masked[i]), label),
                mass,
            )
    tabs /= mass.sum()
    assert tabs.sum(-1).min() > 0 and np.array_equal(tabs[0], tabs[1])
    return tabs


def pull(prior, event, choose):
    board, scout, service, bits, masked = event
    old = m.recover(board.history)
    x = m.decode(scout, service.first("same", True)) ^ int(old[scout.cell])
    tabs = menu(prior, board, scout.cell, x, masked)
    out, pool = z.output_map(board)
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


def value(tabs, prior, pool):
    mass = tabs * prior[:, None]
    scores = mass.reshape(3, 2, 8) @ pool
    return scores.max(2).sum(1)


def variance(state):
    joint = state.sum((0, 2))
    weights = joint.sum(1)
    p = joint[:, 1] / weights
    return float(weights @ (p - weights @ p) ** 2)


def bonus(state, signs, tab, bit):
    amount = 0.0
    for mat in tab:
        ev = mat.sum(1)
        nxt = t.advance(state, ev, len(signs), [*signs, bit])
        amount += (t.mode(state) @ ev) * variance(nxt)
    return amount


def choose(state, signs, style, tabs, bits, pool):
    score = value(tabs, t.mode(state), pool)
    tied = np.flatnonzero(score >= score.max() - f.EPS)
    if style == 0 or len(tied) == 1 or len(signs) == 23:
        return int(tied[0])
    info = np.array([style * bonus(state, signs, tabs[j], bits[j]) for j in tied])
    return int(tied[f.rank(info)])


def pick(mat, prior, pool):
    p = mat * prior[:, None]
    return f.rank(p.ravel() @ pool / p.sum())


def policy(seed, block, k, counts, style):
    prior = z.law(counts[k % 2])
    state = t.start()
    signs = []
    rows = []
    for event in release(seed, block, k):
        row = pull(
            prior, event, lambda *args, state=state: choose(state, signs, style, *args)
        )
        rows.append(row)
        signs.append(row[6])
        state = t.advance(state, row[3].sum(1), len(rows) - 1, signs)
    return rows


def compare(streams, arms, control, seed, k):
    assert all(len(stream) == 24 for stream in streams)
    pairs = []
    changed = False
    for frames in zip(*streams, strict=True):
        hits, ids, answers, diag = {}, {}, {}, {}
        truth = []
        for row, methods, extras in frames:
            board, s, i, _, out, _, _, _ = row
            assert board == frames[0][0][0] and s.scout == frames[0][0][1].scout
            assert s.calls["same"][0] == frames[0][0][1].calls["same"][0]
            assert len(s.calls) == 1 and len(s.calls["same"]) == 2
            assert not answers.keys() & methods.keys()
            ans = {name: out[index] for name, index in methods.items()}
            grade = s.grade({**ans, **dict(enumerate(out))})
            target = [j for j in range(len(out)) if all(grade[j])]
            assert len(target) == 1
            truth.append(out[target[0]])
            for name, q in ans.items():
                hits[name] = grade[name]
                ids[name] = i
                answers[name] = q
            diag.update(extras)
        assert set(answers) == set(arms) and answers["memory"] == answers["direct"]
        diverged = ids["memory"] != ids[control]
        first = diverged and not changed
        moved = truth[0] != truth[1]
        if not changed:
            assert not moved
        diff = int(all(hits["memory"])) - int(all(hits[control]))
        diag.update(
            first=int(first),
            later=int(changed),
            changed=int(moved),
            firstgain=int(first) * diff,
            latergain=int(changed) * diff,
            movedgain=int(moved) * diff,
            stablegain=int(not moved) * diff,
            dirchange=int(frames[0][0][6] != frames[1][0][6]),
        )
        changed |= diverged
        pairs.append((hits, ids, answers, diag))
    return r.summarize(pairs, arms, r.split(seed, 4, k))


def reader(stream, tag):
    history = []
    state = t.start()
    rows = []
    for n, row in enumerate(stream):
        _, _, _, mat, _, pool, sign, _ = row
        j = pick(mat, t.mode(state), pool)
        ids = {tag: j}
        diag = {}
        if tag == "memory":
            full = t.external(history)
            np.testing.assert_allclose(state, full, atol=1e-12, rtol=0)
            test = n in (6, 12, 18)
            delta = (
                t.audit(
                    history,
                    state,
                    lambda s, mat=mat, pool=pool: pick(mat, t.mode(s), pool),
                )
                if test
                else 0
            )
            diag = {"revision": int(test), "restored": int(delta)}
            ids.update(
                direct=pick(mat, t.mode(full), pool), now=f.rank(mat.ravel() @ pool)
            )
        elif tag == "analytic":
            ids["plain"] = f.rank(mat.ravel() @ pool)
        rows.append((row, ids, diag))
        history.append((mat.sum(1), sign))
        state = t.advance(state, history[-1][0], n, [q[1] for q in history])
    return rows


def batch(seed):
    counts = m.train(seed, z.Clock)
    return [
        compare(
            [
                reader(policy(seed, 4, k, counts, style), name)
                for style, name in ((1, "memory"), (0, "analytic"), (-1, "reverse"))
            ],
            ARMS,
            "analytic",
            seed,
            k,
        )
        for k in range(8)
    ]


def study(seeds):
    return {"version": a.version(), "batches": [batch(seed) for seed in seeds]}


if __name__ == "__main__":
    print(json.dumps(study(SEEDS), sort_keys=True, allow_nan=False))
