"""Bound the effect of omitted relation mass before skipping a full projection."""

import json

import numpy as np
import rtm_repair_memodaydory_violetauk as run
import torch

a, c, core, g, z = run.world, run.c, run.core, run.g, run.z
SEEDS = range(128301001, 128301005)
RATES = (0.065, 0.145, 0.225, 0.285)
WIDTHS = (4, 8, 16)


def safe(gap, mass):
    return gap * mass > (1 - mass) + 1.0e-10


def margin(ev, values):
    w = np.sort(
        np.where(np.arange(8) // 2 != ev.i[:, None] // 2, values, -np.inf), axis=1
    )
    return w[:, -1] - w[:, -2]


def select(ev, values, rank):
    return a.prev.world.best(a.prev.world.tied(ev, values), rank)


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
        counts = np.zeros((3, 8), int)
        sizes = np.zeros(3)
        errors = np.zeros(3)
        for dev, obs, ev, x, _, _ in blocks:
            _, _, y, _, s, q = run.layer3.representation(sys[0], sys[1], x)
            p, _ = a.prior(ctx, y, par, slot=(s, q))
            first = g.evidence(net, k, ev, obs)
            L = a.likelihood(first, par)
            weights = a.shared(p, L)
            post = core.norm(weights * L)
            joint = post.mean(0)
            errors[0] = max(errors[0], abs(post - joint).max())
            order = np.argsort(-joint, kind="stable")
            rank = a.ranks(sr)
            view = core.prepare(pre, ev)
            full = core.Channel(
                pre, view, run.live.predict(weights, rho, obs, par, True)
            )
            scores = full.score(dev.task, ev)
            j = select(ev, scores, rank)
            candidates = []
            for size in WIDTHS:
                take = order[:size]
                h = core.norm(weights[:, take])
                tab = (1 - par["eps"]) * g.fit.t.tables(k, h @ g.P[take], obs) + par[
                    "eps"
                ] / 16
                channel = core.Channel(pre, view, tab)
                vals = channel.score(dev.task, ev)
                choice = select(ev, vals, rank)
                w = post[:, take].sum(1)
                active = safe(margin(ev, vals), w)
                assert not np.any(active & (choice != j))
                errors[1] = max(
                    errors[1], float((np.abs(scores - vals).max(1) - (1 - w)).max())
                )
                candidates.append((take, channel, choice, active, w))
            rec = z.execute(dev, ev, j)
            complete = g.evidence(net, k, rec, obs)
            final = core.norm(weights * a.likelihood(complete, par))
            target = g.c.take(full.update(rec), dev.task)
            actual = target.round(12) >= 0
            for n, (take, channel, choice, active, w) in enumerate(candidates):
                mass = final[:, take].sum(1)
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
