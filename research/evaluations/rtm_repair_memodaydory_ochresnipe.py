"""Bound the effect of omitted relation mass before skipping a full projection."""

import json

import numpy as np
import rtm_repair_memodaydory_rubypewee as run
import torch

a, c, core, g, z = run.world, run.c, run.core, run.g, run.z
SEEDS = range(129501001, 129501005)
RATES = (0.06, 0.14, 0.21, 0.28)
WIDTHS = (8, 16, 24)


def safe(gap, mass):
    return gap * mass > (1 - mass) + 1.0e-10


def margin(ev, values):
    w = np.sort(
        np.where(np.arange(8) // 2 != ev.i[:, None] // 2, values, -np.inf), axis=1
    )
    return w[:, -1] - w[:, -2]


def select(ev, values, rank):
    return a.prev.world.best(a.prev.world.tied(ev, values), rank)


def tied_proof(channel, job, ev, v, mass):
    _, r, _, a, m = channel.par
    q = channel.q
    signs = np.choose(job, [1.0, 1.0, -1.0])
    w = channel.read() * ev.due[:, None]
    gaps = []
    for op in (0, 1):
        u = q[:, 0] * r[0, op] + q[:, 2] * r[2, op]
        z = q[:, 1] * r[1, op] + q[:, 3] * r[3, op]
        main = a * np.where(
            job == 0, ((u - z) * w) @ core.S, ((u + z) * w) @ core.S * signs
        )
        diff = q[:, op] * r[op, op] - q[:, op + 2] * r[op + 2, op]
        cross = (diff * w @ core.PAIRS).reshape(-1, 4, 4) * (a * m)
        gaps.append((abs(main[:, None]) - abs(cross)).min(2))
    margin = np.stack(gaps, -1).reshape(len(w), 8)
    top = run.world.prev.world.tied(ev, v)
    allow = np.arange(8) // 2 != ev.i[:, None] // 2
    best = np.where(top, v, np.inf).min(1)
    challenger = np.where(allow & ~top, v, -np.inf).max(1)
    outside = safe(best - challenger, mass)
    same = ~(top[:, ::2].any(1) & top[:, 1::2].any(1))
    stable = (~top | (margin * mass[:, None] > 2 * (1 - mass[:, None]) + 1.0e-10)).all(
        1
    )
    return outside & same & stable & (top.sum(1) > 1)


def trial(seed, rate):
    rng = np.random.default_rng(seed)
    sr = np.random.default_rng(seed + 10000)
    sys, D = run.live.prepare(seed, rng)
    par = run.fit.train(sys, D, np.random.default_rng(seed + 30000), rate)
    net, rho, k, wires = sys[3:]
    pre = core.setup(net)
    out = []
    for path in a.paths():
        old, notes, blocks = a.draw(rng, wires, path, rate, False)
        ctx = c.start(run.layer3.posterior(g.evidence(net, k, old, notes), par))
        counts = np.zeros((3, 12), int)
        sizes = np.zeros(3)
        errors = np.zeros(3)
        for dev, obs, ev, x, _, _ in blocks:
            _, _, _y, _, _s, _q = run.layer3.representation(sys[0], sys[1], x)
            p = run.fit.prior(ctx, par)
            first = g.evidence(net, k, ev, obs)
            L = a.likelihood(first, par)
            weights = a.mixed(p, L)
            post = core.norm(weights * L)
            order = np.argsort(-post, axis=1, kind="stable")
            rank = a.ranks(sr)
            view = core.prepare(pre, ev)
            full = core.Channel(
                pre, view, run.live.predict(weights, rho, obs, par, True)
            )
            scores = full.score(dev.task, ev)
            j = select(ev, scores, rank)
            candidates = []
            for size in WIDTHS:
                take = order[:, :size]
                h = core.norm(np.take_along_axis(weights, take, axis=1))
                tab = (1 - par["eps"]) * g.fit.t.tables(
                    k, np.einsum("ij,ijk->ik", h, g.P[take]), obs
                ) + par["eps"] / 16
                channel = core.Channel(pre, view, tab)
                vals = channel.score(dev.task, ev)
                choice = select(ev, vals, rank)
                w = np.take_along_axis(post, take, axis=1).sum(1)
                unique = safe(margin(ev, vals), w)
                multi = tied_proof(channel, dev.task, ev, vals, w)
                active = unique | multi
                diff = (
                    a.prev.world.tied(ev, scores) != a.prev.world.tied(ev, vals)
                ).any(1)
                errors[0] = max(errors[0], float((active & diff).sum()))
                assert not np.any(active & (choice != j))
                errors[1] = max(
                    errors[1], float((np.abs(scores - vals).max(1) - (1 - w)).max())
                )
                candidates.append(
                    (take, channel, choice, active, w, unique, multi, diff)
                )
            rec = z.execute(dev, ev, j)
            complete = g.evidence(net, k, rec, obs)
            final = core.norm(weights * a.likelihood(complete, par))
            target = g.c.take(full.update(rec), dev.task)
            actual = target.round(12) >= 0
            for n, (take, channel, choice, active, w, unique, multi, diff) in enumerate(
                candidates
            ):
                mass = np.take_along_axis(final, take, axis=1).sum(1)
                val = g.c.take(channel.update(rec), dev.task)
                errors[2] = max(
                    errors[2],
                    float(
                        (np.abs(target - val * mass[:, None]).max(1) - (1 - mass)).max()
                    ),
                )
                sign = val.round(12) >= 0
                changed = (sign != actual).any(1)
                enough = safe(abs(val).min(1), mass)
                ok = active & enough
                counts[n] += [
                    len(j),
                    int((choice != j).sum()),
                    int(changed.sum()),
                    int(active.sum()),
                    int(enough.sum()),
                    int(ok.sum()),
                    int((ok & changed).sum()),
                    int(ok.all()),
                    int(unique.sum()),
                    int(multi.sum()),
                    int((multi & enough).sum()),
                    int(diff.sum()),
                ]
                sizes[n] += w.sum()
            ctx = a.advance(ctx, first, complete, par, True)
        assert max(errors) < 1.0e-10 and not counts[:, 6].any(), errors
        out.append(
            {
                "counts": counts.tolist(),
                "mass": sizes.tolist(),
                "error": errors.tolist(),
            }
        )
    return out


def study(seeds=SEEDS):
    torch.set_num_threads(1)
    return [trial(s, r) for s, r in zip(seeds, RATES, strict=True)]


if __name__ == "__main__":
    print(json.dumps(study(), sort_keys=True, allow_nan=False))
