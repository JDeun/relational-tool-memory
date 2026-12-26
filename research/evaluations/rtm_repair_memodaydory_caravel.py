"""CARAVEL. Frozen tests on unseen context distributions and independent new tools."""

import json
import sys
from typing import NamedTuple

import rtm_repair_memodaydory_foresheet as f
import rtm_repair_memodaydory_galleon as g
import torch

T = torch.Tensor
VARIANTS = ("matrix", "remove", "reverse", "noCov", "noVariance", "exact")
METHODS = VARIANTS + (
    "mean",
    "output",
    "nonlinear",
    "linear",
    "population",
    "independent",
    "uniform",
)


def trained(path, seed):
    with open(path) as file:
        source = json.load(file)[str(seed)]
    return {key: torch.tensor(source[key], dtype=g.DT) for key in g.HEADS}


def product(weights):
    table = weights.reshape(-1, 3, 2)
    return (table.sum(2, keepdim=True) * table.sum(1, keepdim=True)).flatten(1)


def policies(net, counts, theta):
    mem = g.memory(net, g.statistics(counts))
    posterior = {k: g.estimate(net, mem, theta["matrix"], k) for k in VARIANTS}
    literal = g.estimate(net, mem, theta["matrix"], "matrix", True)
    errors = {}
    for k, other in (("exact", posterior["exact"]), ("sequential", literal)):
        errors[k] = float((posterior["matrix"] - other).abs().max())
        g.require(errors[k] < 1e-9, "Readout mismatch")
    for k in ("mean", "output", "nonlinear"):
        posterior[k] = g.estimate(net, mem, theta[k], k)
    posterior["linear"] = g.predict(None, counts, theta["linear"], "linear")
    posterior["population"] = g.population(counts)
    posterior["uniform"] = torch.full_like(literal, 1 / 6)
    posterior["independent"] = product(posterior["matrix"])
    plans = {}
    for k in f.KINDS:
        plans[k] = {h: f.plan(posterior[h], k) for h in METHODS}
        a = plans[k]["matrix"]
        for b in (f.plan(literal, k), plans[k]["exact"]):
            g.require(all(u.equal(v) for u, v in zip(a, b)), "Decision mismatch")
    return plans, errors


def snapshot(net, log, theta):
    counts = g.history(log)
    mem = g.memory(net, g.statistics(counts))
    increment = g.write(mem, theta)
    state = mem.previous.state + increment
    hidden = g.respond(net, mem, theta, "matrix")
    post = g.estimate(net, mem, theta, "matrix")
    result = {
        "counts": counts,
        "write": increment,
        "state": state,
        "hidden": hidden,
        "posterior": post,
    }
    for k in f.KINDS:
        plan = f.plan(post, k)
        result[k + "First"] = plan.actions[:, :1]
        result[k + "Before"] = plan.answers[:, :1]
        result[k + "Plan"] = torch.cat(plan, 1)
    return result


def restore(net, log, theta, n=32):
    trail = log.clone()
    original = snapshot(net, trail, theta)

    def toggle():
        trail[:n, 0, 1, 0] ^= 1
        return snapshot(net, trail, theta)

    edited = toggle()
    undone = toggle()
    again = toggle()
    change = {}
    for key, v in original.items():
        u = edited[key]
        g.require(v.equal(undone[key]) and u.equal(again[key]), "Failed restoration")
        g.require(v[n:].equal(u[n:]), "Unrelated context changed")
        change[key] = int((v[:n] != u[:n]).flatten(1).any(1).sum())
    return change


class Cases(NamedTuple):
    index: T
    cell: T
    probes: T
    target: T


def draws(truth, seed, tools=16):
    rng = torch.Generator().manual_seed(seed * 100 + 65)
    idx = torch.arange(len(truth)).repeat_interleave(tools)
    cells = torch.multinomial(truth, tools, replacement=True, generator=rng).flatten()
    p, e = g.SUPPORT[cells].T
    u = torch.rand(len(idx), 8, dtype=g.DT, generator=rng)
    z = (u[:, :2] < p[:, None]) ^ (u[:, 2:4] < e[:, None])
    check = u[:, 4:6] < e[:, None]
    probes = torch.stack([z, check], 2).long()
    actual = (u[:, 6] < p).long()
    target = actual * 2 + (actual ^ (u[:, 7] < e).long())
    return Cases(idx, cells, probes, target)


def label(code, k):
    return code // 2 if k == "F" else code % 2 if k == "Z" else code


def hits(answer, truth):
    diff = answer ^ truth
    return torch.stack(((diff // 2 == 0), (diff % 2 == 0)), 1)


def responses(plan, k, cases, flip):
    trace = f.apply(plan, cases.index, cases.probes ^ int(flip))
    truth = label(cases.target ^ int(flip), k)
    before = plan.answers[cases.index, 0]
    after = trace[:, 0]

    def score(a):
        return hits(a, truth) if k == "joint" else (a == truth)[:, None]

    return trace, score(before), score(after)


FIELDS = (
    "n",
    "beforeH",
    "beforeJ",
    "H",
    "J",
    "fixH",
    "loseH",
    "fixJ",
    "loseJ",
    "checks",
    "firstZ",
    "firstE",
    "secondZ",
    "secondE",
    "diffFirst",
    "diffTrace",
    "diffAnswer",
    "winH",
    "lossH",
    "winJ",
    "lossJ",
)


def record(output, control):
    trace, pre, post = output
    ref, _, other = control
    joint, old, base = post.all(1), pre.all(1), other.all(1)
    return torch.stack(
        (
            torch.ones_like(joint),
            pre.sum(1),
            old,
            post.sum(1),
            joint,
            (post & ~pre).sum(1),
            (pre & ~post).sum(1),
            joint & ~old,
            old & ~joint,
            (trace[:, 1:] != 0).sum(1),
            trace[:, 1] == 1,
            trace[:, 1] == 2,
            trace[:, 2] == 1,
            trace[:, 2] == 2,
            ref[:, 1] != trace[:, 1],
            (ref[:, 1:] != trace[:, 1:]).any(1),
            ref[:, 0] != trace[:, 0],
            (other & ~post).sum(1),
            (post & ~other).sum(1),
            base & ~joint,
            joint & ~base,
        ),
        1,
    )


def breakdown(values, group):
    out = torch.zeros(6, values.size(1), dtype=torch.long)
    return out.index_add_(0, group, values).tolist()


def evaluate(plans, truth, cases, flip):
    rows = {}
    for k, models in plans.items():
        jobs = {h: responses(v, k, cases, flip) for h, v in models.items()}
        rows[k] = {}
        for h, policy in models.items():
            cells = record(jobs[h], jobs["matrix"])
            expected = f.expect(policy, truth, k, flip)
            rows[k][h] = {
                "sample": cells.sum(0).tolist(),
                "byCell": breakdown(cells, cases.cell),
                "expected": expected.mean(0).tolist(),
            }
    return rows


@torch.no_grad()
def measure(path, seed):
    params = trained(path, seed)
    net = g.network(seed)
    truth = g.families(seed, 512, 512)
    old = g.collect(truth, 64, seed * 100 + 64)
    plans, errors = policies(net, g.history(old), params)
    audit = restore(net, old, params["matrix"])
    cases = draws(truth, seed)
    return {
        "maxError": errors,
        "restoration": audit,
        "normal": evaluate(plans, truth, cases, False),
        "shift": evaluate(plans, truth, cases, True),
    }


if __name__ == "__main__":
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    results = {i: measure(sys.argv[1], i) for i in list(g.SEEDS)[:4]}
    print(
        json.dumps(
            {
                "sampleFields": FIELDS,
                "expectedFields": ("H", "J", "checks", "net"),
                "comparison": "matrix minus named method",
                "seeds": results,
            },
            sort_keys=True,
            allow_nan=False,
        )
    )
