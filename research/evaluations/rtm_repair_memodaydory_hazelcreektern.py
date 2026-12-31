"""Price a single signed intervention before observing the selected reply."""

import json
from functools import lru_cache
from itertools import permutations

import numpy as np
import rtm_repair_memodaydory_oceanfieldjay as own
from rtm_repair_memodaydory_oceanfieldjay import a, b, d, f, lut, q, x

SEEDS = range(284301001, 284301009)
LAYOUT = [v for v in permutations(range(6), 5) if v[-2] < v[-1]]
LOOKUP = {v: i for i, v in enumerate(LAYOUT)}


@lru_cache(maxsize=4)
def kernel(flag, pure):
    # (layout, first reply, action cell, next reply, target pair, H, group, mode)
    law = x.law(flag) / 12000
    table = np.zeros((360, 2, 2, 2, 4, 2, 10, 2))
    group = q.d.e.u.LINK
    bits = a.BITS
    assert len(LOOKUP) == 360
    for i, (w, first, third, l, r) in enumerate(LAYOUT):
        label = bits[:, l] * 2 + bits[:, r]
        for act, cell in enumerate((first, third)):
            z = bits[:, w] * 8 + bits[:, cell] * 4 + label
            mass = (law @ np.eye(16)[z]).reshape(10, 2, 2, 4)
            for h in range(2):
                for mode in range(2):
                    flip = (mode ^ (h * group[:, w, cell].astype(int))) & int(
                        not (act and pure)
                    )
                    row = np.where(flip[:, None, None, None], mass[:, :, ::-1, :], mass)
                    table[i, :, act, :, :, h, :, mode] = row.transpose(1, 2, 3, 0)
    assert np.max(abs(table.sum((1, 3, 4)) - 1)) < 1e-12
    return table.reshape(360, 2, 2, 2, 4, 40)


def value(table, priors):
    vals = (table.reshape(-1, 40) @ priors.reshape(len(priors), 40).T).reshape(
        360, 2, 2, 2, 4, -1
    )
    return vals.max(4).sum(3).max(2).sum(1).mean(0)


def verify(table, gm, event, first, p):
    board, scout, *_ = event
    u, v = sorted(t.cell for t in board.final)
    layout = (scout.cell, board.options[0].cell, board.options[2].cell, u, v)
    cell = table[LOOKUP[layout], first] @ gm.ravel()
    vals = cell.max(2).sum(1) / cell.sum((1, 2))
    expected = p.sum(0).max(2).sum(1)[[0, 2]]
    assert np.max(abs(vals - expected)) < 1e-10


def choose(table, s, p, tabs, mask, signs):
    assert np.max(abs(p[:, 0] - p[:, 1])) < 1e-12
    weights = p[:, 0].sum((0, 2))
    next_states = np.stack(
        [
            x.marginal(x.update(s, tabs[:, 0, y].sum(2), mask, [*signs, bit]))
            for bit in (0, 1)
            for y in (0, 1)
        ]
    )
    values = value(table, next_states).reshape(2, 2) @ weights
    assert np.all((values >= 0.25 - 1e-12) & (values <= 1 + 1e-12))
    return values


def live(events, flag, tick, prefer):
    s = x.prior()
    signs, records, ref = [], [], []
    law = x.law(flag)
    info = None
    for n, event in enumerate(events, 1):
        gm = x.marginal(s)
        pre = q.tools.prepare(event, law, gm.sum(0))
        masks = q.bits(event)
        p = x.forecast(gm, masks, pre[2], pre[4])
        table = kernel(flag, not event[4][2])
        verify(table, gm, event, pre[1], p)
        i = x.select(p)
        if n == tick:
            v = choose(table, s, p, pre[2], masks[0], signs)
            chosen = int(v[1] > v[0] + 1e-12)
            options = event[3][:2]
            i = options.index(chosen if prefer else 1 - chosen)
            price = p.sum(0).max(2).sum(1)
            info = {
                "tick": tick,
                "chosen": chosen,
                "values": v.tolist(),
                "cost": float(price.max() - price[i]),
            }
        row, known = q.tools.observe(event, pre, i)
        mask = masks[i]
        pack = q.v.packet(row, known, pre[2])
        joint = p[:, i, row[7][1]]
        joint = joint / joint.sum()
        post = x.decode(gm, mask, row[3])
        ans = post.ravel() @ pack[2]
        assert abs(ans - joint.sum(0)).max() < 1e-10 and q.rank(ans) == q.rank(
            joint.sum(0)
        )
        signs.append(row[6])
        s = x.update(s, row[3], mask, signs)
        records.append((row, pack, mask, post, joint, p))
        ref.append((s.tobytes(), ans))
    return records, ref, info


def logs(records, ref, coef, weights, model, bank, prefer):
    frames = d.adaptive(records, coef, True)
    out = []
    for (row, pack, mask, post, joint, _), (_, ans), (_, compact, _, _) in zip(
        records, ref, frames, strict=True
    ):
        if prefer:
            pred = {"memory": ans, "direct": joint.sum(0), "learned": compact}
            h = q.h.predict(post, q.v.full(pack, weights), model)
            pred.update(
                reader=q.predict(post, pack, bank, model),
                erased=h["erased"],
                opposite=h["opposite"],
                output_fixed=h["residual"],
            )
        else:
            pred = {"reverse": ans, "reverse_learned": compact}
        out.append((row, pred))
    return out


def compare(seed, k, kind, interrupt, weights, model, bank, models, tick):
    def path(prefer):
        return live(
            x.release(seed, k, kind, interrupt, x.truth(seed, k)), k % 2, tick, prefer
        )

    paths = [path(True), path(False)]
    (positive, first, info), (negative, second, other) = paths
    assert info == other
    assert first[: tick - 1] and all(
        l[0] == r[0] for l, r in zip(first[: tick - 1], second[: tick - 1], strict=True)
    )
    lhs, rhs = positive[tick - 1][0], negative[tick - 1][0]
    assert lhs[6] == info["chosen"] and lhs[6] != rhs[6] and lhs[7] == rhs[7]
    assert np.allclose(first[tick - 1][1], second[tick - 1][1])
    pivot = q.v.c.pivot(seed, k) - 1
    damaged = [x.check(rows, ref, pivot) for rows, ref, _ in paths]
    damage = [
        q.rank(y) != q.rank(p) for (_, y), (_, p) in zip(first, damaged[0], strict=True)
    ]
    pairs = [
        logs(rows, ref, models[0], weights, model, bank, i == 0)
        for i, (rows, ref, _) in enumerate(paths)
    ]
    result = own.report(seed, k, kind, interrupt, pairs, damage)
    routes = {name: (i, name) for i, path in enumerate(pairs) for name in path[0][1]}
    items = [
        q.v.c.record(frames, routes, damage[n], n)
        for n, frames in enumerate(zip(*pairs, strict=True))
    ]
    info["next"] = [q.a.summary([i], tuple(routes)) for i in items[tick : tick + 3]]
    result["intervention"] = info
    return result


def batch(seed, idx, weights, model, bank, models):
    return [
        compare(
            seed,
            k,
            q.u.KINDS[(idx + k) % 4],
            (idx + k) % 8 >= 4,
            weights,
            model,
            bank,
            models,
            int(a.stream(seed, 109, k).integers(6, 22)),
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
