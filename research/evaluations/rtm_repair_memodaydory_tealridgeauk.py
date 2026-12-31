"""Exact marginalization for a new finite, changing tool service."""

import json

import numpy as np
import rtm_repair_memodaydory_clearfenlark as q
from rtm_repair_memodaydory_clearfenlark import (
    Endpoint,
    ReadOnly,
    a,
    b,
    clock,
    draw,
    edges,
    f,
    g,
    lut,
    query,
    r,
    t,
)

SEEDS = range(282101001, 282101009)


def release(seed, k, pattern, interrupt, truth):
    block = 4
    turn, latest = edges(seed, k)
    first = a.stream(seed, 107, k).permutation(6)
    second = np.array([0, 1, 3, 2, 4, 5])[first]
    links = first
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
        if n == turn and pattern != "stable":
            links = second
        if n == latest and pattern in ("again", "return"):
            links = (
                first if pattern == "return" else np.array([0, 1, 4, 3, 2, 5])[first]
            )
        old, now = draw(rw, k % 2, links)
        past = clock.Clock.observe(old, h, (2016, 2018))
        x, y, w, b, c, _ = order.permutation(6).tolist()
        scout = clock.make(left, w, (2018, 2020), a.TRAIN, 0)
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
        if truth:
            group = np.empty(6, dtype=int)
            group[links] = np.repeat(np.arange(2), 3)
            for index in (0, 2):
                cell = options[index].cell
                flag = int(masked[index] and group[w] == group[cell])
                keys[cell] = (keys[cell][0], mode ^ flag)
        s = Endpoint(ReadOnly, None, keys, scout, options, final)
        yield a.Board(k % 2, past, options, final), scout, s, bits, masked
        selected = s.calls["same"][1][0]
        signs.append(bits[selected])
        if n + 1 == cut:
            orientation ^= 1
        assigned = orientation
        prob = 0.42 if n < lag else t.e.TRUE[assigned ^ signs[n - lag]]
        if flip.random() < (0.5 if interrupt and 6 <= n + 1 < 16 else prob):
            mode ^= 1


def law(flag):
    p = np.zeros((10, 64))
    e = 0.5 if flag else 0.2
    p[:, 0] = 0.95 * (1 - e) ** 2
    p[:, 63] = 0.95 * e**2
    p[:, a.BITS.sum(1) == 1] = 0.05 / 6
    for i, code in enumerate(q.j.z.v.c.b.GROUPS):
        p[i, [code, 63 - code]] = 0.95 * e * (1 - e)
    counts = np.rint(12000 * p).astype(int)
    assert np.all(counts.sum(1) == 12000)
    return counts


def lookup():
    links = q.d.e.u.LINK

    def relabel(perm):
        new = links[:, perm][:, :, perm]
        same = (new[:, None] == links[None]).all((2, 3))
        assert np.all(same.sum(1) == 1)
        return same.argmax(1)

    base = np.arange(10)
    one = relabel([0, 1, 3, 2, 4, 5])
    two = relabel([0, 1, 4, 3, 2, 5])
    return np.array(
        [[base, base, base], [base, one, one], [base, one, two], [base, one, base]]
    )


MAP = lookup()
PROJECT = np.eye(10)[MAP].reshape(-1, 10)


def prior():
    # H, schedule, outage, phase, initial group, lag, cut, orientation, mode.
    s = np.zeros((2, 4, 2, 3, 10, 3, 2, 2, 2))
    s[:, :, :, 0, :, :, 0] = 1
    return s / s.sum()


def marginal(s):
    z = s.sum((2, 5, 6, 7)).reshape(2, -1, 2)
    return PROJECT.T @ z


def transition(s, signs):
    n = len(signs)
    for j, start in enumerate((6, 15)):
        if start <= n < start + 5:
            moved = s[:, :, :, j] / (start + 5 - n)
            s[:, :, :, j] -= moved
            s[:, :, :, j + 1] += moved
    if 6 <= n <= 18:
        moved = s[..., 0, :, :] / (19 - n)
        s[..., 0, :, :] -= moved
        s[..., 1, :, :] += moved[..., ::-1, :]
    p = np.empty((2, 3, 2))
    for lag in range(3):
        p[:, lag] = 0.42 if n <= lag else t.e.TRUE[np.arange(2) ^ signs[-lag - 1]]
    if 6 <= n < 16:
        p[1] = 0.5
    p = p[None, None, :, None, None, :, None, :, None]
    return s * (1 - p) + s[..., ::-1] * p


def update(s, ev, mask, signs):
    like = np.stack([x[MAP] for x in (ev, q.swap(ev, mask))])
    s = s * like[:, :, None, :, :, None, None, None, :]
    return transition(s / s.sum(), signs)


def forecast(gm, masks, tabs, pool, explicit=False):
    v0 = q.j.votes(tabs, pool, gm[0], explicit)
    v1 = np.stack(
        [
            q.j.votes(tabs[:, i : i + 1], pool, q.swap(gm[1], ms), explicit)[0]
            for i, ms in enumerate(masks)
        ]
    )
    p = np.stack([v0, v1])[..., :4]
    assert np.allclose(p.sum((0, 2, 3)), 1)
    return p


def decode(gm, mask, ev):
    return q.e.posterior(gm[0] + q.swap(gm[1], mask), ev)


def measure(p):
    # p is the conditional joint distribution of interpretation and final answer.
    h = p.sum(1)
    z = p.sum(0)
    return [
        float(h[1]),
        float(h.max()),
        float(z.max()),
        float(p.max(1).sum() - z.max()),
        int(q.rank(p[0] / h[0]) != q.rank(p[1] / h[1])),
    ]


def replay(records, flip):
    s = prior()
    signs = []
    frames = []
    for n, (row, pack, mask, *_) in enumerate(records):
        post = decode(marginal(s), mask, row[3])
        signs.append(row[6] ^ int(flip == n))
        s = update(s, row[3], mask, signs)
        frames.append((s.tobytes(), post.ravel() @ pack[2]))
    return frames


def select(p):
    return q.rank(p.sum(0).max(2).sum(1))


def live(events, flag, weights, model, bank, choose=select):
    laws = law(flag)
    s = prior()
    base = marginal(s)
    records, signs, ref = [], [], []
    for event in events:
        gm = marginal(s)
        prepared = q.tools.prepare(event, laws, gm.sum(0))
        tabs, pool = prepared[2], prepared[4]
        masks = q.bits(event)
        p = forecast(gm, masks, tabs, pool)
        act = choose(p)
        row, known = q.tools.observe(event, prepared, act)
        mask = masks[act]
        pack = q.v.packet(row, known, tabs)
        y = row[7][1]
        joint = p[:, act, y] / p[:, act, y].sum()
        post = decode(gm, mask, row[3])
        reset = decode(base, mask, row[3])
        ans = post.ravel() @ pack[2]
        direct = joint.sum(0)
        assert np.max(abs(ans - direct)) < 1e-11 and q.rank(ans) == q.rank(direct)
        entry = q.v.full(pack, weights)
        alt = q.h.predict(post, entry, model)
        reader = q.predict(post, pack, bank, model)
        assert np.max(abs(reader - alt["direct"])) < 1e-10 and q.rank(reader) == q.rank(
            alt["direct"]
        )
        preds = {
            "memory": ans,
            "direct": direct,
            "reset": reset.ravel() @ pack[2],
            "reader": reader,
            "external": alt["direct"],
            "erased": alt["erased"],
            "opposite": alt["opposite"],
            "output_fixed": alt["residual"],
            "neutral": joint[0] / joint[0].sum(),
            "coupled": joint[1] / joint[1].sum(),
        }
        signs.append(row[6])
        s = update(s, row[3], mask, signs)
        assert abs(s[1].sum() - joint[1].sum()) < 1e-10
        records.append((row, pack, mask, preds, joint, p))
        ref.append((s.tobytes(), ans))
    assert len(records) == 24 and not any(r[0][1].done for r in records)
    return records, ref


def check(records, ref, pivot):
    bad = replay(records, pivot)
    for flip in (None, pivot, None):
        for (s, p), (target, y) in zip(
            replay(records, flip), ref if flip is None else bad, strict=True
        ):
            assert s == target and p.tobytes() == y.tobytes()
    return bad


def truth(seed, k):
    return int(a.stream(seed, 108, k).integers(2))


def report(seed, k, kind, interrupt, records, bad):
    logs = [(r[0], r[3]) for r in records]
    result = q.u.score(seed, k, kind, logs, bad)
    damage = sum(
        q.rank(pred["memory"]) != q.rank(y)
        for (_, pred), (_, y) in zip(logs, bad, strict=True)
    )
    result.update(
        interrupt=interrupt,
        damaged_answers=damage,
        hidden=truth(seed, k),
        trace=[measure(r[4]) for r in records],
    )
    return result


def run(seed, k, kind, interrupt, weights, model, bank):
    events = release(seed, k, kind, interrupt, truth(seed, k))
    records, ref = live(events, k % 2, weights, model, bank)
    bad = check(records, ref, q.v.c.pivot(seed, k) - 1)
    return report(seed, k, kind, interrupt, records, bad)


def batch(seed, idx, weights, model, bank):
    return [
        run(seed, k, q.u.KINDS[(idx + k) % 4], (idx + k) % 8 >= 4, weights, model, bank)
        for k in range(8)
    ]


def study(seeds):
    weights, _ = f.develop(seeds[0] + 30000, 4)
    before = f.snapshot(weights)
    model = b.reader(seeds[0] + 40000, weights)
    bank = lut.catalog(weights)
    reports = [batch(s, i, weights, model, bank) for i, s in enumerate(seeds)]
    assert before == f.snapshot(weights)
    return {"version": a.version(), "batches": reports}


if __name__ == "__main__":
    print(json.dumps(study(SEEDS), sort_keys=True, allow_nan=False))
