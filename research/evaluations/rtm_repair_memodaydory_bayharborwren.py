"""Keep a lossless posterior across requests using only currently predictive axes."""

import json

import numpy as np
import rtm_repair_memodaydory_greenmountpipit as two
from rtm_repair_memodaydory_greenmountpipit import a, b, d, f, lut, own, q, x

SEEDS = range(284901001, 284901009)


def initial():
    # channel, H, lag, cut status, orientation, present group, mode
    shape = (1, 2, 3, 1, 2, 10, 2)
    return np.full(shape, 1 / 240), None


def footprint(state):
    return sum(t.size for t in state if t is not None)


def unpack(state, n):
    active, off = state
    if off is None:
        return active
    assert 6 <= n <= 15
    # During the outage, the orientation at entry and the unknown cut are independent.
    p = (n - 5) / 13
    mixed = np.stack([(1 - p) * off, p * off[:, :, :, ::-1, :]], 3)
    return active + 0.5 * mixed[..., None]


def marginal(state, n):
    return unpack(state, n).sum((0, 2, 3, 4))


def advance(state, obs, signs):
    n = len(signs)
    active, off = state
    if n == 16:
        active, off = unpack(state, 15), None
    on = active * obs[None, :, None, None, None, :, :]
    if off is not None:
        off = off * obs.mean(2)[None, :, None, None, :]
    norm = on.sum() + (0 if off is None else off.sum())
    on = on / norm
    if off is not None:
        off = off / norm
    if n == 6:
        on = np.concatenate((on, np.zeros_like(on)), 0) * 0.5
        off = on[:, :, :, 0].sum(-1)
        on = np.concatenate((on, np.zeros_like(on)), 3)
    if 6 <= n <= 19:
        on = two.transport(on, n)
        if off is not None:
            off = two.transport(off[..., None], n)[..., 0].copy()
    if 6 <= n <= 18:
        share = on[:, :, :, 0] / (19 - n)
        on[:, :, :, 0] -= share
        on[:, :, :, 1] += share[:, :, :, ::-1, :, :]
        if n == 18:
            on = on[:, :, :, 1:2].copy()
    if n == 19:
        on = on.sum(0, keepdims=True)
    rate = np.array(
        [
            [0.42, 0.42] if n <= i else x.t.e.TRUE[np.arange(2) ^ signs[-1 - i]]
            for i in range(3)
        ]
    )
    p = rate[None, None, :, None, :, None, None]
    on = on * (1 - p) + on[..., ::-1] * p
    assert on.flags.owndata and (off is None or off.flags.owndata)
    return on, off


def fingerprint(state):
    return tuple(None if t is None else (t.shape, t.tobytes()) for t in state)


def live(events, flag):
    state = initial()
    reference = x.prior()
    law = x.law(flag)
    signs, records, sizes = [], [], []
    error = 0.0
    for n, event in enumerate(events):
        gm = marginal(state, n)
        pre = q.tools.prepare(event, law, gm.sum(0))
        masks = q.bits(event)
        probs = x.forecast(gm, masks, pre[2], pre[4])
        other = x.forecast(x.marginal(reference), masks, pre[2], pre[4])
        act = x.select(probs)
        assert act == x.select(other)
        row, known = q.tools.observe(event, pre, act)
        pack = q.v.packet(row, known, pre[2])
        mask = masks[act]
        post = x.decode(gm, mask, row[3])
        ans = post.ravel() @ pack[2]
        alt = own.answer(other, act, row[7][1])
        assert q.rank(ans) == q.rank(alt)
        signs.append(row[6])
        sizes.append(footprint(state))
        state = advance(state, d.like(row, mask), signs)
        reference = x.update(reference, row[3], mask, signs)
        error = max(
            error,
            float(np.max(abs(marginal(state, n + 1) - x.marginal(reference)))),
            float(np.max(abs(ans - alt))),
            float(np.max(abs(probs - other))),
        )
        assert error < 1e-10 and reference.size == 11520
        records.append(
            (
                row,
                pack,
                mask,
                {"memory": ans, "direct": alt},
                post,
                masks,
                pre[2],
                fingerprint(state),
            )
        )
    assert sizes == [240] * 6 + [1200] * 10 + [960] * 2 + [480] + [240] * 5
    return records, error, sizes


def replay(records, omit):
    s = initial()
    signs, frames = [], []
    for n, (row, pack, mask, *_) in enumerate(records, 1):
        ans = x.decode(marginal(s, n - 1), mask, row[3]).ravel() @ pack[2]
        obs = d.like(row, mask)
        signs.append(row[6])
        s = advance(s, np.ones_like(obs) if omit == n else obs, signs)
        frames.append((fingerprint(s), ans))
    return frames


def check(records, pivot):
    ref = [(z[7], z[3]["memory"]) for z in records]
    bad = replay(records, pivot)
    for omit in (None, pivot, None):
        for (s, p), (target, y) in zip(
            replay(records, omit), ref if omit is None else bad, strict=True
        ):
            assert s == target and p.tobytes() == y.tobytes()
    return [q.rank(r[1]) != q.rank(z[1]) for r, z in zip(ref, bad, strict=True)]


def run(seed, k, kind, interrupt, weights, model, bank, models):
    def stream():
        return x.release(seed, k, kind, interrupt, x.truth(seed, k))

    path, error, sizes = live(stream(), k % 2)
    small, _ = two.live(stream(), k % 2)
    for r in small:
        r[3]["two"] = r[3].pop("memory")
        del r[3]["direct"]
    paths = {"memory": path, "two": small, **two.baselines(stream, k % 2, models[0])}
    losses = {
        name: own.diagnose(rows, name, weights, model, bank)
        for name, rows in paths.items()
    }
    damage = check(path, q.v.c.pivot(seed, k))
    result = own.report(
        seed,
        k,
        kind,
        interrupt,
        [[(r[0], r[3]) for r in rows] for rows in paths.values()],
        damage,
    )
    result.update(loss=losses, error=error, sizes=sizes)
    return result


def batch(seed, idx, weights, model, bank, models):
    return [
        run(
            seed,
            k,
            q.u.KINDS[(idx + k) % 4],
            (idx + k) % 8 >= 4,
            weights,
            model,
            bank,
            models,
        )
        for k in range(8)
    ]


def study(seeds):
    weights, _ = f.develop(seeds[0] + 30000, 4)
    before = f.snapshot(weights)
    model = b.reader(seeds[0] + 40000, weights)
    bank = lut.catalog(weights)
    models = d.fit(seeds[0] + 50000)
    reports = [batch(s, i, weights, model, bank, models) for i, s in enumerate(seeds)]
    assert before == f.snapshot(weights)
    return {
        "version": a.version(),
        "batches": reports,
        "fit": [coef.tolist() for coef in models],
    }


if __name__ == "__main__":
    print(json.dumps(study(SEEDS), sort_keys=True, allow_nan=False))
