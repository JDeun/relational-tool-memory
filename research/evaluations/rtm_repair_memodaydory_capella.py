"""CAPELLA. Compare a learned residual read with four-moment decision rules."""

import json
import sys

import rtm_repair_memodaydory_gyro as y
import torch
from rtm_repair_memodaydory_caravel import FIELDS, Cases, hits, label, record
from rtm_repair_memodaydory_gyro import az, g, require
from rtm_repair_memodaydory_transit import a, f

PRIMARY = "residual.matrix"
KINDS = ("F", "joint", "Z")


def scores(moments, kind):
    """Unconditional contributions for stop and Z0,Z1,E0,E1 observations."""
    A, G, B, C = moments.unbind(1)
    o = torch.ones_like(B)
    z = torch.zeros_like(B)
    m = torch.stack((o, o / 2, o / 2, (1 + B) / 2, (1 - B) / 2), 1)
    x = torch.stack((z, A / 2, -A / 2, z, z), 1)
    w = torch.stack((z, G / 2, -G / 2, z, z), 1)
    r = torch.stack((B, B / 2, B / 2, (B + C) / 2, (B - C) / 2), 1)
    if kind == "joint":
        u = m.new_tensor([1, 1, -1, -1])
        v = m.new_tensor([1, -1, 1, -1])
        both = (
            m[..., None] + x[..., None] * u + w[..., None] * v + r[..., None] * u * v
        ) / 4
        per = m[..., None] / 2 + (x[..., None] * u + w[..., None] * v) / 4
    else:
        per = both = (
            m[..., None] + (x if kind == "F" else w)[..., None] * m.new_tensor([1, -1])
        ) / 2
    return per, both


def routes(values):
    return torch.stack(
        (values[:, 0], values[:, 1] + values[:, 2], values[:, 3] + values[:, 4]), 1
    )


def policy(moments, kind):
    h, j = scores(moments, kind)
    reward = (h + j) / 2
    answers = f._best(reward)
    choices = routes(f._select(reward, answers))
    choices[:, 1:] -= 1 / 128
    return answers, f._best(choices)


def expected(plan, payoffs):
    answers, actions = plan
    h, j = [f._select(routes(f._select(v, answers)), actions) for v in payoffs]
    c = (actions != 0).double()
    return torch.stack((h, j, c, (h + j) / 2 - c / 128), 1)


def trace(plan, cases):
    answers, first = plan
    action = first[cases.index]
    use = action.nonzero().flatten()
    node = torch.zeros_like(action)
    channel = action[use] - 1
    node[use] = 1 + 2 * channel + cases.probes[use, channel]
    return torch.stack(
        (answers[cases.index, node], action, torch.zeros_like(action)), 1
    )


def observe(plan, cases, kind):
    path = trace(plan, cases)
    truth = label(cases.target, kind)

    def score(ans):
        return hits(ans, truth) if kind == "joint" else (ans == truth)[:, None]

    return path, score(plan[0][cases.index, 0]), score(path[:, 0])


def targets(grid, seed):
    rng = torch.Generator().manual_seed(seed * 100 + 22)
    prob, flip, e = y.hidden(grid, 16, rng)
    u = torch.rand(len(grid), 16, 4, dtype=g.DT, generator=rng)
    bit = u[:, :, 0] < prob
    err = (u[:, :, 1] < e) ^ flip
    actual = u[:, :, 2] < prob
    raw = actual ^ (u[:, :, 3] < e) ^ flip
    return Cases(
        torch.arange(len(grid)).repeat_interleave(16),
        flip.long().flatten(),
        torch.stack((bit ^ err, err), 2).long().flatten(0, 1),
        (2 * actual.long() + raw.long()).flatten(),
    )


def estimates(net, log, weights):
    freq, mem, cal = a.prepare(net, log)
    inputs = (net, mem, cal, freq)
    stats = y.empirical(freq)
    base = y.apply(stats, weights["ridge"])
    out = {
        "empirical": stats,
        "ridge": base,
        "six": y.apply(freq / 8, weights["six"]),
        "prior": y.moments(y.GRID).mean(0).expand_as(base),
        "population": y.posterior(freq),
        "fixed": y.posterior(freq, y.GRID[21:24]),
    }
    for name in ("internal", "residual"):
        for key in y.KEYS:
            task = name + "." + key
            init = base if name == "residual" else weights["mean"]
            out[task] = init + az.contrasts(*inputs, weights[task], key).flatten(1) / 4
    for key in ("exact", "literal", "remove", "reverse", "noFeedback"):
        out[key] = base + az.contrasts(*inputs, weights[PRIMARY], key).flatten(1) / 4
    maximum = max(
        float((out[PRIMARY] - out[ref]).abs().max()) for ref in ("exact", "literal")
    )
    require(maximum < 1e-9, "read mismatch")
    return out, maximum


def snapshot(net, log, weights):
    freq, mem, cal = a.prepare(net, log)
    theta = weights[PRIMARY]
    pred = az.read(net, mem, cal, theta, "matrix")
    state = mem.previous.state + az.s.materialize(
        az.s.factors(torch.cat((mem.x, cal), 1), theta, "matrix")
    )
    base = y.apply(y.empirical(freq), weights["ridge"])
    correction = az.decode(pred, theta).flatten(1) / 4
    return {
        "counts": freq,
        "context": cal,
        "state": state,
        "first": pred.first,
        "direction": az.s.next_query(
            net, mem, az.s.position(net, pred.route)
        ).direction,
        "second": pred.second,
        "base": base,
        "correction": correction,
        "estimate": base + correction,
    }


def edits(net, log, weights, cases):
    picks = a.pairs(log)
    valid = picks[0]
    levels = [log]
    for _ in range(3):
        levels.append(a.exchange(levels[-1], picks))
    states = [snapshot(net, h, weights) for h in levels]

    def changes(v, mask):
        x, y, undo, redo = v
        require(
            x.equal(undo) and y.equal(redo) and x[~mask].equal(y[~mask]),
            "edit interference",
        )
        return int((x != y).reshape(len(x), -1).any(1).sum())

    rows = {
        name: changes([state[name] for state in states], valid) for name in states[0]
    }
    require(rows["counts"] == int(valid.sum()) and not rows["context"], "invalid edit")
    for kind in KINDS:
        for name in ("base", "estimate"):
            paths = [trace(policy(state[name], kind), cases) for state in states]
            rows[kind + name] = [
                changes([p[:, i] for p in paths], valid[cases.index]) for i in (1, 0)
            ]
    return rows


def aggregate(data, group):
    return data.new_zeros(15, data.size(1)).index_add_(0, group, data).tolist()


def report(seed, weights):
    params = {m: torch.tensor(x, dtype=g.DT) for m, x in weights.items()}
    net = g.network(seed)
    idx, history = y.sample(seed, False)
    predictions, error = estimates(net, history, params)
    plans = {
        kind: {m: policy(x, kind) for m, x in predictions.items()} for kind in KINDS
    }
    cases = targets(y.GRID[idx], seed)
    group = idx // 3
    results = {}
    for kind, decisions in plans.items():
        outcomes = {m: observe(p, cases, kind) for m, p in decisions.items()}
        for ref in ("exact", "literal"):
            require(
                all(
                    x.equal(z)
                    for x, z in zip(decisions[PRIMARY], decisions[ref], strict=True)
                ),
                "decision discrepancy",
            )
        values = scores(predictions["population"], kind)
        actual = scores(y.moments(y.GRID[idx]), kind)
        bound = expected(decisions["population"], values)
        data = {}
        for name, p in decisions.items():
            obs = record(outcomes[name], outcomes[PRIMARY])
            ev = expected(p, values)
            regret = bound[:, -1] - ev[:, -1]
            require(float(regret.min()) >= -2e-12, "upper bound")
            data[name] = {
                "actual": obs.sum(0).tolist(),
                "expected": ev.mean(0).tolist(),
                "latent": expected(p, actual).mean(0).tolist(),
                "regret": float(regret.mean()),
                "groups": aggregate(obs, group[cases.index]),
                "group_sums": aggregate(ev, group),
            }
        results[kind] = data
    return {
        "scores": results,
        "max_error": error,
        "changes": edits(net, history, params, cases),
        "sizes": group.bincount(minlength=15).tolist(),
    }


def full_check():
    """Integrate all histograms. Compare separately with rational DAVIS runs."""
    from itertools import combinations_with_replacement
    from math import factorial, prod

    freq = []
    factor = []
    for sample in combinations_with_replacement(range(6), 8):
        row = [sample.count(i) for i in range(6)]
        freq.append(row)
        factor.append(factorial(8) // prod(factorial(x) for x in row))
    freq = torch.tensor(freq, dtype=g.DT)
    joint = y.table(y.GRID)[None] ** freq[:, None, :]
    prob = joint.prod(-1).mean(1) * freq.new_tensor(factor)
    require(abs(float(prob.sum()) - 1) < 1e-12, "prior mixture")
    exact = y.posterior(freq)
    return {
        kind: {
            name: (prob @ expected(policy(m, kind), scores(exact, kind))).tolist()
            for name, m in [("full", exact), ("empirical", y.empirical(freq))]
        }
        for kind in KINDS
    }


@torch.inference_mode()
def study(path):
    with open(path) as fp:
        fit = json.load(fp)
    return {
        "seeds": {i: report(i, fit[str(i)]) for i in y.SEEDS},
        "fields": FIELDS,
        "primary": PRIMARY,
        "value": ["H", "J", "checks", "net"],
        "environment": [x.tolist()[:2] for x in y.GRID[::3]],
        "enumeration": full_check(),
    }


if __name__ == "__main__":
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    print(json.dumps(study(sys.argv[1]), sort_keys=True, allow_nan=False))
