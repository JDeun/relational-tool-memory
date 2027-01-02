"""Keep the evolving grouping and the latent correction mechanism in joint memory."""

import json

import numpy as np
import rtm_repair_memodaydory_aspenglenrail as h
from rtm_repair_memodaydory_aspenglenrail import a, b, draw, l, m
from rtm_repair_memodaydory_meadowbriarauk import Endpoint, ReadOnly, g, query, r, t, z
from rtm_repair_memodaydory_pearldunefinch import KINDS
from rtm_repair_memodaydory_pinecoveauk import rank

SEEDS = range(268701001, 268701007)
REPEAT = np.tile(b.GRID, (10, 1))
MOVE = np.eye(10) * 0.96 + 0.004


def release(seed, block, k, kind, rewire):
    left_edge, right_edge = m.window(seed, block, k)
    if kind == "steady":
        left_edge = 25
    if kind == "absent":
        right_edge = 25
    turn = int(a.stream(seed, 96, k).integers(6, 13))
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
        if n == turn and rewire:
            links = a.wiring(seed)[1]
        old, now = draw(rw, k % 2, links)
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
        if flip.random() < (0.5 if left_edge <= n + 1 < right_edge else prob):
            mode ^= 1


def prepare(params, flag):
    counts, prior, weights = params
    laws, chosen = z.v.c.sharpen(counts[flag])
    q = np.asarray(chosen[10:], float)
    assert q.sum() == 1 and np.array_equal(q @ laws, z.law(counts[flag]))
    assert np.all(laws @ a.BITS == (laws @ a.BITS)[0])
    state = q[:, None, None, None, None, None, None] * b.start(prior)
    return laws, state, weights[0]


def marginal(state):
    return state.reshape(10, -1, 2).sum(1)


def factor(gm):
    return np.outer(gm.sum(1), gm.sum(0))


def gate(state, post, ev, coef):
    gm = marginal(state)
    strength = (gm * ev).sum(0) / gm.sum(0)
    inputs = np.array(
        [
            1.0,
            2 * state[:, 0].sum() - 1,
            2 * post[:, 0].sum() - 1,
            abs(strength[0] - strength[1]) / strength.sum(),
        ]
    )
    return 1 / (1 + np.exp(-coef @ inputs))


def update(state, ev, signs, coef, method="memory"):
    mass = state * ev[:, None, None, None, None, None, :]
    post = mass / mass.sum()
    x, y = gate(state, post, ev, coef)
    if method == "direct":
        # Normalize each grouping separately, apply its explicit conditional
        # update and restore Bayesian mass before redistributing group labels.
        pg = mass.reshape(10, -1).sum(1)
        prop = np.stack(
            [
                np.zeros_like(q)
                if p == 0
                else p * b.advance(q, obs, signs, change=(x, y))
                for p, q, obs in zip(pg / pg.sum(), state, ev, strict=True)
            ]
        )
        nxt = (MOVE.T @ prop.reshape(10, -1)).reshape(state.shape)
    else:
        ok, off = post[:, 0], post[:, 1]
        pair = np.stack([(1 - x) * ok + y * off, x * ok + (1 - y) * off], axis=1)
        flat = pair.reshape((-1,) + state.shape[3:])
        w = flat.reshape(len(flat), -1).sum(1)
        flat[w == 0] = 1 / flat[0].size
        shifted, _ = l.advance(flat, np.ones(2), signs, False, REPEAT)
        nxt = (shifted * w[:, None, None, None, None]).reshape(state.shape)
        if method != "fixed":
            nxt = 0.96 * nxt + 0.04 * nxt.mean(axis=0)
        if method == "product":
            nxt = nxt.reshape(10, -1).sum(1)[
                :, None, None, None, None, None, None
            ] * nxt.sum(0)
    assert abs(nxt.sum() - 1) < 1e-11
    return nxt


def menu(laws, board, scout, x, masked):
    old = l.h.m.recover(board.history)
    mass = laws * (a.BITS[:, scout.cell] == x)
    label = sum(
        (a.BITS[:, q.cell] ^ old[q.cell]) << (1 - j) for j, q in enumerate(board.final)
    )
    masks = np.stack([a.BITS[:, q.cell] for q in board.options])
    obs = masks[:, None, :] ^ (
        np.asarray(masked)[:, None, None] * np.arange(2)[None, :, None]
    )
    design = np.eye(8)[obs * 4 + label]
    raw = np.einsum("gz,imzy->gimy", mass, design).reshape(10, 3, 2, 2, 4)
    assert np.ptp(mass.sum(1)) == 0
    return raw.transpose(0, 1, 3, 2, 4) / mass[0].sum()


def votes(tabs, pool, gm, explicit=False):
    if explicit:
        return sum(
            gm[j, u] * (tabs[j, :, :, u] @ pool[4 * u : 4 * u + 4])
            for j in range(10)
            for u in range(2)
        )
    assert np.array_equal(pool[:4], pool[4:])
    return np.einsum("gm,giomy->ioy", gm, tabs) @ pool[:4]


def pick(table, i, y):
    score = table[i, y]
    return rank(score / score.sum())


def transact(event, laws, gm, explicit):
    board, scout, s, bits, masked = event
    old = l.h.m.recover(board.history)
    x = l.h.m.decode(scout, s.first("same", True)) ^ int(old[scout.cell])
    if explicit:
        tabs = np.stack([g.menu(law, board, scout.cell, x, masked) for law in laws])
    else:
        tabs = menu(laws, board, scout, x, masked)
    out, pool = l.h.output_map(board)
    q = votes(tabs, pool, gm, explicit)
    i = rank(q.max(2).sum(1))
    request = board.options[i]
    y = l.h.m.decode(request, s.second("same", i)) ^ int(old[request.cell])
    ev = tabs[:, i, y].sum(2)
    row = (board, s, i, ev, out, pool, bits[i], (x, y))
    return row, tabs, q


def replay(trace, start, coef, broken):
    state = start
    signs = []
    outputs = []
    for n, (row, tabs) in enumerate(trace):
        signs.append(row[6] ^ int(broken and n in (3, 9, 15)))
        idx = pick(votes(tabs, row[5], marginal(state)), row[2], row[7][1])
        state = update(state, row[3], signs, coef)
        outputs.append((state, idx))
    return outputs


def live(events, params, method):
    laws, start, coef = params
    state = start
    signs = []
    records = []
    trace = []
    after = []
    for n, event in enumerate(events):
        gm = marginal(state)
        row, tabs, table = transact(event, laws, gm, method == "direct")
        i, y = row[2], row[7][1]
        idx = pick(table, i, y)
        stats = {}
        if method == "memory":
            q = factor(gm)

            def read(prob, tabs=tabs, row=row, i=i, y=y):
                return pick(votes(tabs, row[5], prob), i, y)

            late = votes(tabs, row[5], q)
            ids = {
                "memory": idx,
                "late": pick(late, i, y),
                "opposite": read(gm[:, ::-1]),
                "off": read(np.outer(gm.sum(1), m.OFF)),
            }
            stats = {
                "swap": int(rank(late.max(2).sum(1)) != i),
                "depend": round(1e9 * abs(gm - q).sum() / 2),
                "revision": int(n in (6, 12, 18)),
            }
            trace.append((row, tabs))
        else:
            ids = {method: idx}
        signs.append(row[6])
        state = update(state, row[3], signs, coef, method)
        after.append(state)
        records.append((row, ids, stats))
    if method == "memory":
        bad = replay(trace, start, coef, True)
        for flag in (False, True, False):
            for n, (st, idx) in enumerate(replay(trace, start, coef, flag)):
                ref, answer = bad[n] if flag else (after[n], records[n][1]["memory"])
                assert ref.tobytes() == st.tobytes() and idx == answer
        for (_, ids, d), (_, alt) in zip(records, bad, strict=True):
            d["restored"] = int(d["revision"] and ids["memory"] != alt)
    return records, after


def trial(seed, k, params, kind, rewire):
    args = prepare(params, k % 2)
    logs = []
    held = None
    for method in ("memory", "direct", "product", "fixed"):
        trace, states = live(release(seed, 4, k, kind, rewire), args, method)
        if method == "memory":
            held = states
        if method == "direct":
            for (r, v, stats), (s, w, _), p, q in zip(
                logs[0], trace, held, states, strict=True
            ):
                assert r[2] == s[2] and r[7] == s[7] and v["memory"] == w["direct"]
                tv = abs(p - q).sum() / 2
                assert tv < 1e-11
                stats["tv"] = round(tv * 1e15)
        logs.append(trace)
    report = m.score(seed, k, logs)
    report["rewired"] = rewire
    return report


def batch(seed, kind, rewire):
    params = h.fit(seed)
    return [trial(seed, k, params, kind, rewire) for k in range(8)]


def study(seeds):
    kinds = [KINDS[i % 3] for i in range(len(seeds))]
    return {
        "version": a.version(),
        "kinds": kinds,
        "batches": [batch(seed, kinds[i], i % 6 >= 3) for i, seed in enumerate(seeds)],
    }


if __name__ == "__main__":
    print(json.dumps(study(SEEDS), sort_keys=True, allow_nan=False))
