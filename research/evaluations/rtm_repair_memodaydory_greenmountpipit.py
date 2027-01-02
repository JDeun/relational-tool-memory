"""Collapse relation schedules to two predictive channels under a coarse mode law."""

import json

import numpy as np
import rtm_repair_memodaydory_oceanfieldjay as own
from rtm_repair_memodaydory_oceanfieldjay import a, b, c, d, f, lut, q, x

SEEDS = range(284701001, 284701009)


def transport(s, n):
    # Channels are the first dimension and current group is penultimate.
    y = s.copy()
    if 6 <= n <= 10:
        move = s[0] * (3 / (20 - 3 * (n - 6)))
        y[0] -= move
        y[1] += np.take(move, c.BACK, axis=-2)
    elif 15 <= n <= 19:
        move = s[1] * (2 / (15 - 2 * (n - 15)))
        y[1] -= move
        y[0] += 0.5 * (
            np.take(move, c.FIRST, axis=-2)
            + np.take(move, np.argsort(c.AGAIN), axis=-2)
        )
    return y


def initial():
    s = np.zeros((2, 2, 10, 2))
    s[0] = 0.025
    return s


def reference():
    s = np.zeros((2, 4, 3, 10, 2))
    s[:, :, 0] = 1 / 160
    return s


def full_step(s, obs, n):
    z = s * np.stack([m[x.MAP] for m in obs])
    z /= z.sum()
    for phase, start in enumerate((6, 15)):
        if start <= n < start + 5:
            move = z[:, :, phase] / (start + 5 - n)
            z[:, :, phase] -= move
            z[:, :, phase + 1] += move
    p = 0.46 if 6 <= n < 16 else 0.42
    return (1 - p) * z + p * z[..., ::-1]


def project(s):
    return x.PROJECT.T @ s.reshape(2, -1, 2)


def advance(s, obs, n):
    mass = s * obs
    moved = transport(mass / mass.sum(), n)
    p = 0.46 if 6 <= n < 16 else 0.42
    return (1 - p) * moved + p * moved[..., ::-1]


def live(events, flag):
    s = initial()
    ref = reference()
    law = x.law(flag)
    records = []
    error = 0.0
    for n, event in enumerate(events, 1):
        gm = s.sum(0)
        pre = q.tools.prepare(event, law, gm.sum(0))
        masks = q.bits(event)
        p = x.forecast(gm, masks, pre[2], pre[4])
        other = x.forecast(project(ref), masks, pre[2], pre[4])
        act = x.select(p)
        assert act == x.select(other)
        row, known = q.tools.observe(event, pre, act)
        pack = q.v.packet(row, known, pre[2])
        mask = masks[act]
        post = x.decode(gm, mask, row[3])
        ans = post.ravel() @ pack[2]
        alt = own.answer(other, act, row[7][1])
        assert q.rank(ans) == q.rank(alt)
        obs = d.like(row, mask)
        s = advance(s, obs, n)
        ref = full_step(ref, obs, n)
        error = max(
            error,
            float(np.max(abs(s.sum(0) - project(ref)))),
            float(np.max(abs(ans - alt))),
            float(np.max(abs(p - other))),
        )
        assert error < 1e-10 and s.size == 80 and ref.size == 480
        records.append(
            (
                row,
                pack,
                mask,
                {"memory": ans, "direct": alt},
                post,
                masks,
                pre[2],
                s.tobytes(),
            )
        )
    return records, error


def replay(records, omit):
    s = initial()
    frames = []
    for n, (row, pack, mask, *_) in enumerate(records, 1):
        ans = x.decode(s.sum(0), mask, row[3]).ravel() @ pack[2]
        obs = d.like(row, mask)
        s = advance(s, np.ones_like(obs) if omit == n else obs, n)
        frames.append((s.tobytes(), ans))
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


def baselines(stream, flag, coef):
    timed = own.live(stream(), flag, "timed", coef)
    adaptive = own.live(stream(), flag, "memory", coef)
    for rec in adaptive:
        pred = rec[3]
        pred["learned"] = pred.pop("memory")
        pred["learned_external"] = pred.pop("direct")
    return {"timed": timed, "learned": adaptive}


def run(seed, k, kind, interrupt, weights, model, bank, models):
    def stream():
        return x.release(seed, k, kind, interrupt, x.truth(seed, k))

    path, error = live(stream(), k % 2)
    paths = {"memory": path, **baselines(stream, k % 2, models[0])}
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
    result.update(loss=losses, error=error)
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
