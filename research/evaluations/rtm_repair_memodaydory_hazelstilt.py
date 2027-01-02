"""Select a routing direction on paired histories disjoint from fitting and evaluation."""

import json

import numpy as np
import rtm_repair_memodaydory_rainpartridge as base
import torch

g, z, world, layer, core = base.g, base.z, base.world, base.layer, base.core
SEEDS = range(136101001, 136101005)
RATES = (0.045, 0.125, 0.185, 0.27)
CODES = ("eh", "he")
TARGETS = ("loss", "given", "instant", "pair")


def sample(rng, sr, system, mode, rate):
    dev, cue = layer.data.draw(rng, system[-1], mode, rate)
    event = g.start(rng, dev)
    event = event._replace(due=event.due * rng.choice([0.48, 0.79, 0.96], len(event.i)))
    return dev, cue, event, world.ranks(sr)


def count(req):
    a = np.stack(req)
    n, d = a.shape
    whole = len({x.tobytes() for x in a})
    items = sum(len(set(row)) for row in a.T)
    return [n, whole, n - whole, n * d, items, n * d - items, whole * d]


def play(system, pre, par, tokens, branches, given=False):
    dev, cue, event, rank = tokens
    net, k = system[3], system[5]
    view = core.prepare(pre, event)
    first = g.evidence(net, k, event, cue)

    def build(code, ctx):
        return base.build(
            code, system, par, pre, view, ctx, cue, first, None, None, None
        )[1]

    banks = [build(*x) for x in branches]
    own = [base.request(b, dev, event, rank) for b in banks]
    requests = own + ([event.j] if given else [])
    records = {}
    for j in requests:
        key = j.tobytes()
        if key not in records:
            records[key] = z.execute(dev, event, j)
        assert np.array_equal(records[key].j, j)
    accounting = count(requests)
    assert accounting[1] == len(records)
    states = []
    values = []
    for (code, ctx), bank, j in zip(branches, banks, own, strict=True):
        r = records[j.tobytes()]
        val = bank.update(r)
        after = base.advance(code, ctx, first, g.evidence(net, k, r, cue), par, bank)
        states.append(after)
        ref = build(code, ctx).update(records[event.j.tobytes()]) if given else None
        values.append((val, ref))
    return states, values, accounting, own


def grade(dev, values):
    truth, side, seen = g.c.query(dev, dev.task)

    def hits(v):
        pred = g.c.infer(g.c.take(v.round(12), dev.task), side, seen)
        return int((pred == truth).all(-1).sum())

    return [
        [
            hits(own),
            hits(ref) if ref is not None else 0,
            -float(((g.c.take(ref, dev.task) - truth.prod(-1)) ** 2).sum())
            if ref is not None
            else 0.0,
        ]
        for own, ref in values
    ]


def decide(values, signs):
    vals = np.array(values, float)
    s = np.asarray(signs)
    assert vals.shape == (len(signs), 2, 4) and set(signs) <= {-1, 1}
    order = (s < 0).astype(int)
    fwd = vals[np.arange(len(s)), order].sum(0)
    rev = vals[np.arange(len(s)), 1 - order].sum(0)
    diff = vals[:, 0] - vals[:, 1]
    margin = s @ diff
    error = float(abs(fwd - rev - margin).max())
    assert error < 1.0e-9
    tie = abs(margin) <= 1.0e-10
    forward = np.where(tie, s.sum() <= 0, margin > 0)
    rules = {k: "up" if t else "down" for k, t in zip(TARGETS, forward, strict=True)}
    cond = [int(diff[s == v, 3].sum()) for v in (-1, 1)]
    return {
        "rules": rules,
        "ties": tie.tolist(),
        "margin": margin.tolist(),
        "error": error,
        "wins": (diff > 0).sum(0).tolist(),
        "losses": (diff < 0).sum(0).tolist(),
        "forward": fwd.tolist(),
        "reverse": rev.tolist(),
        "positive": int(sum(s > 0)),
        "strata": cond,
        "early": (s @ diff[:, 2]).item(),
        "later": (s @ (diff[:, 3] - diff[:, 2])).item(),
    }


def calibrate(system, par, seed, rate):
    pre = core.setup(system[3])
    rng = np.random.default_rng(seed + 50000)
    sr = np.random.default_rng(seed + 80000)
    signs = []
    values = []
    counts = []
    moves = []
    for i in range(24):
        u = (5 * i + 3) % 22
        v = (u + 7) % 22
        w = (u + 13) % 22
        old, notes = layer.history(rng, system[-1], u, rate)
        ctx = base.restart(layer.start(system[3], system[5], old, notes, par), par)
        for mode in (u, v):
            states, _, cost, _ = play(
                system, pre, par, sample(rng, sr, system, mode, rate), [("ee", ctx)]
            )
            ctx = states[0]
            counts.append(cost)
        strength = round(float(base.decode(ctx[3])[1:].max()), 12)
        signs.append(1 if strength > par["threshold"] else -1)
        initial = ctx[3].copy()
        now = sample(rng, sr, system, w, rate)
        states, first, cost, requested = play(
            system, pre, par, now, [(c, ctx) for c in CODES], True
        )
        assert np.array_equal(initial, ctx[3])
        counts.append(cost)
        later = sample(rng, sr, system, w if i % 2 else u, rate)
        _, last, cost, second = play(
            system, pre, par, later, [("ee", q) for q in states]
        )
        counts.append(cost)
        moves.append([int((a[0] != a[1]).sum()) for a in (requested, second)])
        scores = grade(now[0], first)
        future = grade(later[0], last)
        values.append(
            [
                [loss, ref, own, own + later_score[0]]
                for (own, ref, loss), later_score in zip(scores, future, strict=True)
            ]
        )
    result = decide(values, signs)
    result.update(
        counts=np.array(counts).reshape(24, 4, 7).sum(0).tolist(),
        changed=np.sum(moves, 0).tolist(),
    )
    return result


def train(system, D, seed, rate):
    par = base.train(system, D, np.random.default_rng(seed + 30000), rate)
    data = calibrate(system, par, seed, rate)
    rule = data["rules"]["pair"]
    up_rate = data["positive"] / 24.0
    par.update(
        original_rule=par["rule"],
        rule=rule,
        calibration=data,
        eh_rate=up_rate if rule == "up" else 1.0 - up_rate,
    )
    return par


def study(seeds=SEEDS):
    torch.set_num_threads(1)
    rows = []
    for seed, rate in zip(seeds, RATES, strict=True):
        with torch.enable_grad():
            system, D = base.live.prepare(seed, np.random.default_rng(seed))
        with torch.no_grad():
            rows.append(train(system, D, seed, rate)["calibration"])
    return rows


if __name__ == "__main__":
    print(json.dumps(study(), sort_keys=True, allow_nan=False))
