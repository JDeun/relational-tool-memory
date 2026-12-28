"""Route the last delta using evidence from completed inspections."""

import json
from itertools import product

import numpy as np
import rtm_repair_memodaydory_bronzeknot as world
import rtm_repair_memodaydory_rainparrot as basecase
import torch

core, model, e, g, b, z, law = (
    world.core,
    world.model,
    world.e,
    world.g,
    world.b,
    world.z,
    world.law,
)
w, representation = model.w, basecase.layer3.representation
SEEDS = range(124901001, 124901005)
UNIFORM = np.eye(35)[22]
GRID = tuple(
    product((0.0, 0.6, 0.95), (-0.08, 0.0, 0.08), (-0.08, 0.0, 0.08), (0.4, 1.0))
)


def posterior(like, par):
    return law.base.initial(like, par["eps"])


def init(old, par):
    return posterior(old, par), UNIFORM, np.zeros(2)


def ratios(like, legs, par):
    return par["eps"] + 16 * (1 - par["eps"]) * (like @ np.array(legs).T)


def gained(a, b0, amount=1.0):
    return (np.log1p(amount * (b0 - 1)) - np.log1p(amount * (a - 1))).sum(0)


def finish(ctx, first, complete, par):
    long, recent, acc = ctx
    legs = (long, recent)
    inc = gained(ratios(first, legs, par), ratios(complete, legs, par))
    return long, posterior(complete, par), par["route"][0] * acc + inc


def learn(seqs):
    grid = np.array(GRID)
    values = np.zeros(len(grid))
    for seq in seqs:
        acc = np.zeros((len(grid), 2))
        for a, d in seq:
            cls = (
                np.column_stack((np.zeros(len(grid)), acc + grid[:, 1:3]))
                .round(11)
                .argmax(1)
            )
            gain = np.stack([np.r_[0.0, gained(a, d, s)] for s in (0.4, 1.0)])
            values += gain[(grid[:, 3] == 1.0).astype(int), cls]
            acc = grid[:, :1] * acc + gain[1, 1:]
    return list(GRID[int(values.argmax())])


def train(system, D, rng, rate):
    par, seq = world.train(system, D, rng, rate, True)
    net, k = system[3], system[5]
    rows = []
    for old, _, blocks in seq:
        long, recent, _ = init(old, par)
        path = []
        for _, obs, ev, like in blocks:
            legs = (long, recent)
            path.append(
                (
                    ratios(g.evidence(net, k, ev, obs), legs, par),
                    ratios(like, legs, par),
                )
            )
            recent = posterior(like, par)
        rows.append(path)
    par["route"] = learn(rows)
    return par


def read(s, q, y, code):
    den = q.square().sum(-1, keepdim=True)
    if torch.any(den < 1.0e-14):
        raise ValueError("degenerate query")
    delta = torch.as_tensor(code, dtype=s.dtype) - torch.as_tensor(y, dtype=s.dtype)
    return w.read(s + w.outer(q / den, delta * np.sqrt(3.0)), q).numpy()


def route(ctx, par, mode, slot=None):
    a, b0, trace = ctx
    code = trace + np.asarray(par["route"][1:3])
    if mode == "forget":
        code = code - trace
    if mode == "swap":
        code = trace[::-1] + np.asarray(par["route"][1:3])
    if slot is not None:
        code = read(*slot, code).mean((0, 1))
    scores = np.r_[0.0, code].round(11)
    if mode == "no_long":
        scores[1] = -np.inf
    if mode == "no_recent":
        scores[2] = -np.inf
    index = int(scores.argmax())
    index = {"remove": 0, "long": 1, "recent": 2}.get(mode, index)
    return index, (UNIFORM, a, b0)[index], code


def plan(ctx, par, rho, obs, mode, slot=None):
    index, p, code = route(ctx, par, mode, slot)
    if mode == "reverse":
        obs = obs * np.array([-1, 1, 1, 1])
    weight = par["route"][3]
    p = weight * p + (1 - weight) * UNIFORM
    if mode == "table":
        tab = model.data.task.table(
            None, g.f.kernel(rho), np.broadcast_to(p, (len(obs), 35)), obs, par
        )
    else:
        tab = e.live.predict(p[None], rho, obs, par, True)
    return tab, index, code


def trial(seed, rate):
    rng = np.random.default_rng(seed)
    sys, D = e.live.prepare(seed, rng)
    base, head, _, net, rho, k, wires = sys
    par = train(sys, D, rng, rate)
    pre = core.setup(net)
    counts = np.zeros(9, int)
    errors = np.zeros(3)
    gains = np.zeros(4)
    for path in world.paths():
        old, notes, blocks = world.draw(rng, wires, path, rate, False)
        ctx = init(g.evidence(net, k, old, notes), par)
        for dev, obs, ev, x, _, _ in blocks:
            _, _, y, _, s, q = representation(base, head, x)
            tab, idx, values = plan(ctx, par, rho, obs, "memory", (s, q, y))
            direct, ref, plain = plan(ctx, par, rho, obs, "external")
            assert idx == ref
            first = g.evidence(net, k, ev, obs)
            view = core.prepare(pre, ev)
            legs = ctx[:2]
            probs = np.stack(
                [
                    world.forecast(
                        pre,
                        view,
                        e.live.predict(p[None], rho, obs, par, True),
                        ev,
                        ev.j,
                    )
                    for p in legs
                ],
                1,
            )
            rec = z.execute(dev, ev, ev.j)
            complete = g.evidence(net, k, rec, obs)
            a, d = ratios(first, legs, par), ratios(complete, legs, par)
            u, r = probs.transpose(2, 0, 1, 3)
            take = np.broadcast_to(
                rec.z.astype(int)[:, None, None] + 1, (len(obs), 2, 1)
            )
            ratio = np.take_along_axis(r / u, take, axis=2)[:, :, 0]
            errors = np.maximum(
                errors,
                [
                    abs(values - plain).max(),
                    abs(tab - direct).max(),
                    abs(d / a - ratio).max(),
                ],
            )
            erased = route(ctx, par, "forget")[0]
            swap = route(ctx, par, "swap")[0]
            gain = gained(a, d)
            now = gained(a, d, par["route"][3])
            gains += np.r_[gain, np.r_[0.0, now][idx], np.r_[0.0, now][erased]]
            counts[idx] += 1
            counts[3:] += [
                idx != erased,
                idx != swap,
                int((rec.z == 0).sum()),
                int((gain > 0).sum()),
                int((gain < 0).sum()),
                int((idx != 0) and now[idx - 1] < 0),
            ]
            ctx = finish(ctx, first, complete, par)
    assert max(errors) < 1.0e-10, errors
    return {
        "counts": counts.tolist(),
        "error": errors.tolist(),
        "gain": gains.tolist(),
        "route": par["route"],
    }


def study(seeds=SEEDS):
    torch.set_num_threads(1)
    return [trial(s, r) for s, r in zip(seeds, world.RATES, strict=True)]


if __name__ == "__main__":
    print(json.dumps(study(), sort_keys=True, allow_nan=False))
