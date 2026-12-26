"""CARINA. Conditional reversal after verified events with identical marginals."""

import json
import sys

import rtm_repair_memodaydory_ketch as k
import torch
from rtm_repair_memodaydory_caravel import FIELDS, Cases, f, record, responses
from rtm_repair_memodaydory_ketch import g, require, s

MODES = (*s.TRAIN, "remove", "reverse", "center", "noFeedback", "exact")
SPECIAL = ("matrix", "static", "nonlinear", "population", "zero", "cross")


def parts(t):
    flip = k.hazards(t)
    zero = torch.zeros_like(flip)

    def vector(v):
        return torch.stack((v, zero), 2).flatten(1) / 3

    return vector(1 - flip), vector(flip)


def plan(belief, kind, limit):
    normal, flipped = parts(belief)
    law = f._forecast(normal, kind) + f._forecast(flipped, kind, True)
    mass = law.sum(-1)
    gain = (mass[:, :, None] + 3 * law - law.flip(-1)) / 4 if kind == "joint" else law
    answers = f._best(gain / mass[:, :, None])
    value = f._select(gain, answers)
    actions = torch.zeros(len(belief), 5, dtype=torch.long)
    if limit not in (1, 2):
        raise ValueError("Budget")
    for depth, (lo, hi, end) in ((2, (1, 5, 21)), (1, (0, 1, 5))):
        if depth > limit:
            continue
        p = mass[:, lo:hi, None]
        steps = (
            value[:, hi:end].reshape(len(belief), hi - lo, 2, 2).sum(-1) - f.COST * p
        )
        choices = torch.cat([value[:, lo:hi, None], steps], 2)
        decision = f._best(choices / p)
        actions[:, lo:hi] = decision
        value[:, lo:hi] = f._select(choices, decision)
    return f.Policy(answers, actions)


def expect(policy, sigma, kind):
    a, b = parts(sigma)
    return f.expect(policy, a, kind) + f.expect(policy, b, kind, True)


def targets(sigma, seed):
    rng = torch.Generator().manual_seed(seed * 100 + 22)
    prob, flip = k.hidden(sigma, 16, rng)
    p, h = prob.flatten(), flip.flatten()
    u = torch.rand(len(p), 8, generator=rng, dtype=g.DT)
    z = (u[:, :2] < p[:, None]) ^ (u[:, 2:4] < 0.125) ^ h[:, None]
    err = (u[:, 4:6] < 0.125) ^ h[:, None]
    actual = u[:, 6] < p
    raw = actual ^ (u[:, 7] < 0.125) ^ h
    return Cases(
        torch.arange(len(sigma)).repeat_interleave(16),
        h.long(),
        torch.stack([z, err], 2).long(),
        actual.long() * 2 + raw.long(),
    )


def compressed(log):
    different = (log[:, :, 0, 0] != log[:, :, 1, 1]).double()
    rate = 0.5 + k.GRID * 9 / 128
    n = different.sum(1, keepdim=True)
    return (n * rate.log() + (different.size(1) - n) * (1 - rate).log()).softmax(
        1
    ) @ k.GRID


def pairs(log):
    same, errors = k.categories(log)
    i, j = torch.triu_indices(log.size(1), log.size(1), offset=1)
    valid = (same[:, i] != same[:, j]) & (errors[:, i] != errors[:, j])
    use = valid.any(1)
    chosen = valid[use].long().argmax(1)
    return use, i[chosen], j[chosen]


def exchange(log, picks):
    use, i, j = picks
    a, z = log.unbind(2)
    err = a ^ z
    err[use, i], err[use, j] = err[use, j], err[use, i]
    return torch.stack([a, a ^ err], 2)


def prepare(net, log):
    freq = k.counts(log)
    x, cal = k.features(freq)
    return freq, g.memory(net, x), cal


def snapshot(net, log, theta):
    freq, mem, cal = prepare(net, log)
    weights = k.expand(theta)
    state = mem.previous.state + s.materialize(
        s.factors(torch.cat((mem.x, cal), 1), weights, "matrix")
    )
    output = s.predict(net, mem, cal, weights, "matrix")
    query = s.next_query(net, mem, s.position(net, output.route))
    return {
        "counts": freq,
        "marginals": cal,
        "prefix": mem.previous.state,
        "state": state,
        "first": output.first,
        "side": (output.route < 0)[:, None],
        "direction": query.direction,
        "second": output.second,
        "estimate": (2 * output.hazard - 1)[:, None],
        "posterior": k.posterior(freq)[:, None],
    }


def audit(net, log, theta, cases):
    picks = pairs(log)
    valid = picks[0]
    levels = [log]
    for _ in range(3):
        levels.append(exchange(levels[-1], picks))
    before, after, undo, repeat = [snapshot(net, x, theta) for x in levels]
    effect = {"eligible": int(valid.sum())}
    for key, a in before.items():
        b = after[key]
        require(a.equal(undo[key]) and b.equal(repeat[key]), "Inexact undo")
        require(a[~valid].equal(b[~valid]), "Collateral change")
        effect[key] = int((a != b).flatten(1).any(1).sum())
    require(
        effect["prefix"] == effect["marginals"] == 0
        and effect["eligible"] == effect["counts"],
        "Association isolation",
    )
    for limit in (1, 2):
        for kind in f.KINDS:
            outputs = []
            for state in (before, after, undo, repeat):
                policy = plan(state["estimate"].flatten(), kind, limit)
                outputs.append(f.apply(policy, cases.index, cases.probes))
            a, b, check, recheck = outputs
            require(a.equal(check) and b.equal(recheck), "Trace undo")
            require(
                a[~valid[cases.index]].equal(b[~valid[cases.index]]),
                "Trace interference",
            )
            effect[str(limit) + kind] = [
                int((a[:, 1:] != b[:, 1:]).any(1).sum()),
                int((a[:, 0] != b[:, 0]).sum()),
            ]
    return effect


def estimates(net, log, theta):
    freq, mem, cal = prepare(net, log)
    out = {
        key: k.predict(net, mem, cal, theta.get(key, theta["matrix"]), key)
        for key in MODES
    }
    literal = k.predict(net, mem, cal, theta["matrix"], "literal")
    require(
        (literal - out["matrix"]).abs().max() < 1e-9
        and (out["exact"] - out["matrix"]).abs().max() < 1e-9,
        "Projection",
    )
    out.update(
        linear=k.linear(freq, theta["linear"]),
        population=k.posterior(freq),
        zero=torch.zeros_like(literal),
        cross=compressed(log),
    )
    trees = {}
    for limit in (1, 2):
        trees[limit] = {}
        for kind in f.KINDS:
            group = {key: plan(b, kind, limit) for key, b in out.items()}
            for other in (group["exact"], plan(literal, kind, limit)):
                require(
                    all(x.equal(y) for x, y in zip(group["matrix"], other)),
                    "Different decisions",
                )
            trees[limit][kind] = group
    return out, trees


def grade(group, cases, sigma, kind):
    ref = responses(group["matrix"], kind, cases, False)
    rows = {}
    for m, policy in group.items():
        observed = responses(policy, kind, cases, False)
        score = record(observed, ref)
        detail = {
            "sample": score.sum(0).tolist(),
            "expected": expect(policy, sigma, kind).mean(0).tolist(),
        }
        if m in SPECIAL:
            detail["bySigma"] = [
                score[sigma[cases.index] == x].sum(0).tolist() for x in (-1, 0, 1)
            ]
        rows[m] = detail
    return rows


@torch.no_grad()
def measure(path, seed):
    with open(path) as file:
        theta = {
            key: torch.tensor(x, dtype=g.DT)
            for key, x in json.load(file)[str(seed)].items()
        }
    net = g.network(seed)
    sigma, history = k.data(seed, False)
    est, trees = estimates(net, history, theta)
    cases = targets(sigma, seed)
    out = {
        "edits": audit(net, history, theta["matrix"], cases),
        "mse": {key: float((t - sigma).square().mean()) for key, t in est.items()},
    }
    for limit, kinds in trees.items():
        out[str(limit)] = {
            "scores": {
                kind: grade(group, cases, sigma, kind) for kind, group in kinds.items()
            }
        }
    return out


if __name__ == "__main__":
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    result = {seed: measure(sys.argv[1], seed) for seed in k.SEEDS}
    print(
        json.dumps(
            {
                "seeds": result,
                "expectedFields": ["H", "J", "checks", "net"],
                "sampleFields": FIELDS,
                "comparison": "matrix minus named control",
            },
            sort_keys=True,
            allow_nan=False,
        )
    )
