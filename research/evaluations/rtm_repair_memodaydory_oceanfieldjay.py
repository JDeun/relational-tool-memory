"""Closed-loop choices with independently evolving histories."""

import json

import numpy as np
import rtm_repair_memodaydory_starlingwoodlark as d
import torch
from rtm_repair_memodaydory_starlingwoodlark import a, b, c, f, lut, q, x

SEEDS = range(284101001, 284101009)


def grade(paths):
    assert all(
        len(path) == 24 and all(not r[0][1].done for r in path) for path in paths
    )
    for path in paths:
        for row, preds in path:
            api = row[1]
            assert len(api.calls) == 1 and len(api.calls["same"]) == 2
            assert all(
                v.shape == (4,) and abs(v.sum() - 1) < 1e-9 and v.min() > -1e-10
                for v in preds.values()
            )
            api.grade(dict(enumerate(row[4])))


def report(seed, k, kind, interrupt, paths, damage):
    routes = {key: (i, key) for i, path in enumerate(paths) for key in path[0][1]}
    assert len(routes) == sum(len(path[0][1]) for path in paths)
    grade(paths)
    items = [
        q.v.c.record(frames, routes, damage[n], n)
        for n, frames in enumerate(zip(*paths, strict=True))
    ]
    return q.v.c.report(seed, k, kind, interrupt, items, routes, damage)


def step(state, obs, signs, coef):
    return d.step(
        torch.from_numpy(state[None]),
        torch.from_numpy(obs[None]),
        torch.tensor([d.match(signs)], dtype=torch.float64),
        len(signs),
        coef,
        True,
    ).numpy()[0]


def distribution(state, tag):
    return (
        np.broadcast_to(state[None, :, None] / 4, (2, 10, 2))
        if tag == "groups"
        else state
    )


def move(gm, obs, signs, tag, coef):
    if tag == "memory":
        return step(gm, obs, signs, coef)
    z = gm * obs
    moved = c.transport(z / z.sum(), len(signs), "timed")
    return moved.sum((0, 2)) if tag == "groups" else moved


def answer(p, i, y):
    z = p[:, i, y].sum(0)
    return z / z.sum()


def live(events, flag, tag, coef):
    s = np.full(10, 0.1) if tag == "groups" else np.full((2, 10, 2), 0.025)
    mirror = s.copy()
    signs, observed = [], []
    law = x.law(flag)
    for event in events:
        gm = distribution(s, tag)
        pre = q.tools.prepare(event, law, gm.sum(0))
        masks = q.bits(event)
        p = x.forecast(gm, masks, pre[2], pre[4])
        i = x.select(p)
        if tag == "memory":
            alt = x.forecast(mirror, masks, pre[2], pre[4])
            assert i == x.select(alt) and np.max(abs(p - alt)) < 1e-10
        row, known = q.tools.observe(event, pre, i)
        pack = q.v.packet(row, known, pre[2])
        mask = masks[i]
        post = x.decode(gm, mask, row[3])
        ans = post.ravel() @ pack[2]
        assert abs(ans - answer(p, i, row[7][1])).max() < 1e-10
        preds = {tag: ans}
        signs.append(row[6])
        obs = d.like(row, mask)
        s = move(gm, obs, signs, tag, coef)
        if tag == "memory":
            direct = answer(alt, i, row[7][1])
            assert q.rank(ans) == q.rank(direct) and abs(ans - direct).max() < 1e-10
            preds["direct"] = direct
            mirror = d.external(mirror, obs, d.match(signs), len(signs), coef.numpy())
            assert abs(mirror - s).max() < 1e-10
        observed.append((row, pack, mask, preds, post, masks, pre[2], s.tobytes()))
    return observed


def losses(p, i, y, ans):
    joint = p.sum(0)
    values = joint.max(2).sum(1)
    prob = joint[i, y] / joint[i, y].sum()
    return (
        float(values.max() - values[i]),
        float(prob.max() - prob[q.rank(ans)]),
        float(np.square(ans - prob).sum()),
    )


def diagnose(observed, tag, weights, model, bank):
    # This pass begins only after the action trajectory has been fixed.
    s = x.prior()
    signs, metrics = [], []
    for row, pack, mask, preds, post, masks, tabs, _ in observed:
        gm = x.marginal(s)
        p = x.forecast(gm, masks, tabs, row[5])
        i, y = row[2], row[7][1]
        metrics.append(losses(p, i, y, preds[tag]))
        if tag == "memory":
            exact = answer(p, i, y)
            reset = x.decode(np.full((2, 10, 2), 0.025), mask, row[3]).ravel() @ pack[2]
            options = q.h.predict(post, q.v.full(pack, weights), model)
            reader = q.predict(post, pack, bank, model)
            assert (
                q.rank(reader) == q.rank(options["direct"])
                and abs(reader - options["direct"]).max() < 1e-10
            )
            preds.update(
                exact_read=exact,
                reset=reset,
                reader=reader,
                erased=options["erased"],
                opposite=options["opposite"],
                output_fixed=options["residual"],
            )
        signs.append(row[6])
        s = x.update(s, row[3], mask, signs)
    return metrics


def replay(records, coef, omit):
    s = np.full((2, 10, 2), 0.025)
    signs, frames = [], []
    for n, (row, pack, mask, *_) in enumerate(records, 1):
        ans = x.decode(s, mask, row[3]).ravel() @ pack[2]
        signs.append(row[6])
        obs = d.like(row, mask)
        s = step(s, np.ones_like(obs) if n == omit else obs, signs, coef)
        frames.append((s.tobytes(), ans))
    return frames


def check(observed, coef, pivot):
    ref = [(r[7], r[3]["memory"]) for r in observed]
    bad = replay(observed, coef, pivot)
    for omit in (None, pivot, None):
        for (s, p), (target, y) in zip(
            replay(observed, coef, omit), ref if omit is None else bad, strict=True
        ):
            assert s == target and p.tobytes() == y.tobytes()
    return [q.rank(r[1]) != q.rank(z[1]) for r, z in zip(ref, bad, strict=True)]


def exact(events, flag, coef):
    law = x.law(flag)
    s = x.prior()
    state = np.full((2, 10, 2), 0.025)
    signs, logs = [], []
    for event in events:
        gm = x.marginal(s)
        pre = q.tools.prepare(event, law, gm.sum(0))
        masks = q.bits(event)
        p = x.forecast(gm, masks, pre[2], pre[4])
        i = x.select(p)
        row, known = q.tools.observe(event, pre, i)
        pack = q.v.packet(row, known, pre[2])
        mask = masks[i]
        ans = answer(p, i, row[7][1])
        shadow = x.decode(state, mask, row[3]).ravel() @ pack[2]
        signs.append(row[6])
        state = step(state, d.like(row, mask), signs, coef)
        s = x.update(s, row[3], mask, signs)
        logs.append((row, {"exact": ans, "assisted": shadow}))
    return logs


def run(seed, k, kind, interrupt, weights, model, bank, models):
    def stream():
        return x.release(seed, k, kind, interrupt, x.truth(seed, k))

    coef = models[0]
    own = {
        tag: live(stream(), k % 2, tag, coef) for tag in ("memory", "timed", "groups")
    }
    other = exact(stream(), k % 2, coef)
    loss = {tag: diagnose(path, tag, weights, model, bank) for tag, path in own.items()}
    damage = check(own["memory"], coef, q.v.c.pivot(seed, k))
    paths = [[(r[0], r[3]) for r in path] for path in own.values()]
    result = report(seed, k, kind, interrupt, [*paths, other], damage)
    result.update(loss=loss)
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
