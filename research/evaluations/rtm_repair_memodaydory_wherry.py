"""WHERRY. Sealed calibration, edits and selection on fresh contexts."""

import json
import sys

import rtm_repair_memodaydory_forepeak as p
import rtm_repair_memodaydory_steerage as s
import torch
from rtm_repair_memodaydory_forepeak import f
from rtm_repair_memodaydory_steerage import g, l, require

c = l.c
BLOCKS = (
    "matrix",
    "static",
    "output",
    "nonlinear",
    "remove",
    "reverse",
    "center",
    "noFeedback",
    "exact",
)
PRIMARY = ("matrix", "static", "population", "shrink", "nonlinear")
GROUP_COST = 8 * f.COST / 16


def trained(path, seed):
    with open(path) as file:
        src = json.load(file)[str(seed)]
    return {k: torch.tensor(src[k], dtype=g.DT) for k in s.TRAIN}


def build(net, mem, cal, theta, mode):
    return s.predict(net, mem, cal, theta.get(mode, theta["matrix"]), mode)


def estimate(net, mem, cal, theta, raw, bits, paired):
    preds = {m: build(net, mem, cal, theta, m) for m in BLOCKS}
    detail = preds["matrix"]
    forward = build(net, mem, cal, theta, "literal")
    errors = {}
    for k, instance in (("literal", forward), ("exact", preds["exact"])):
        errors[k] = max(float((v - u).abs().max()) for v, u in zip(detail, instance))
        require(errors[k] < 1e-9, "Dynamic expansion mismatch")
    dist = {k: (v.mixture, v.hazard) for k, v in preds.items()}
    exact_h = l.risk(bits, paired)
    dist.update(
        population=(raw, exact_h),
        shrink=(raw, l.risk(bits, paired, 0.5)),
        neutral=(raw, torch.full_like(exact_h, 0.5)),
        directH=(detail.mixture, exact_h),
        directMix=(raw, detail.hazard),
    )
    route = {
        "left": int((detail.route < 0).sum()),
        "sideChangedWithoutFeedback": int(
            ((detail.route < 0) != (preds["noFeedback"].route < 0)).sum()
        ),
        "sideChangedWithoutWrite": int(
            ((detail.route < 0) != (preds["remove"].route < 0)).sum()
        ),
        "routeDifference": float(
            (detail.route - preds["noFeedback"].route).abs().mean()
        ),
    }
    plans = {}
    for k in f.KINDS:
        group = {m: p.policy(w, h, k) for m, (w, h) in dist.items()}
        for other in (group["exact"], p.policy(forward.mixture, forward.hazard, k)):
            require(
                all(x.equal(y) for x, y in zip(group["matrix"], other)), "Tree mismatch"
            )
        plans[k] = group
    return dist, plans, route, errors


def trace(net, log, bits, paired, theta):
    mem = g.memory(net, g.statistics(g.history(log)))
    cal = l.features(bits, paired)
    changes = s.materialize(s.factors(torch.cat((mem.x, cal), 1), theta, "matrix"))
    out = s.predict(net, mem, cal, theta, "matrix")
    q = s.next_query(net, mem, s.position(net, out.route))
    state = {
        "state": mem.previous.state + changes,
        "write": changes,
        "first": out.first,
        "route": out.route[:, None],
        "side": (out.route < 0)[:, None],
        "query": q.direction,
        "second": out.second,
        "mixture": out.mixture,
        "hazard": out.hazard[:, None],
    }
    for k in f.KINDS:
        plan = p.policy(out.mixture, out.hazard, k)
        state[k + "First"] = plan.actions[:, :1]
        state[k + "Before"] = plan.answers[:, :1]
        state[k + "Tree"] = torch.cat(plan, 1)
    return state


def revision(net, log, bits, paired, theta, signal, n=32):
    log = log.clone()
    bits = bits.clone()

    def snapshot():
        return trace(net, log, bits, paired, theta)

    def toggle():
        if signal:
            bits[:n, 0] ^= 1
        else:
            log[:n, 0, 1, 0] ^= 1
        return snapshot()

    original = snapshot()
    changed = toggle()
    again = toggle()
    redo = toggle()
    effect = {}
    for key, x in original.items():
        y = changed[key]
        require(x.equal(again[key]) and y.equal(redo[key]), "Failed undo/reapply")
        require(x[n:].equal(y[n:]), "Unrelated case")
        effect[key] = int((x != y).flatten(1).any(1).sum())
    return effect


def assessment(truth, h, k, cases, group):
    control = c.responses(group["matrix"], k, cases, False)
    values = {}
    for m, plan in group.items():
        observed = c.responses(plan, k, cases, False)
        comparison = c.record(observed, control)
        expected = (1 - h[:, None]) * f.expect(plan, truth, k) + h[:, None] * f.expect(
            plan, truth, k, True
        )
        expected[:, 3] -= GROUP_COST
        record = {
            "sample": comparison.sum(0).tolist(),
            "expected": expected.mean(0).tolist(),
        }
        if m in PRIMARY:
            record["byH"] = (
                torch.zeros(5, len(c.FIELDS), dtype=torch.long)
                .index_add_(0, (4 * h[cases.index]).long(), comparison)
                .tolist()
            )
            record["byCell"] = c.breakdown(comparison, cases.cell)
        values[m] = record
    return values


@torch.no_grad()
def evaluate(path, seed):
    net = g.network(seed)
    theta = trained(path, seed)
    data = l.context(seed, False)
    counts = g.history(data.log)
    mem = g.memory(net, g.statistics(counts))
    raw = g.population(counts)
    reports = {}
    trees = {}
    for mode, bits in data.signals.items():
        paired = mode != "single"
        cal = l.features(bits, paired)
        dist, plans, route, errors = estimate(net, mem, cal, theta, raw, bits, paired)
        trees[mode] = plans
        h = l.GRID[data.world, 1]
        reports[mode] = {
            "route": route,
            "errors": errors,
            "squared": {
                m: [
                    float((v - h).square().sum()),
                    float((v[h == 0.5] - 0.5).square().sum()),
                    int((h == 0.5).sum()),
                ]
                for m, (_, v) in dist.items()
            },
        }
        if mode in ("single", "pair"):
            reports[mode]["edits"] = {
                k: revision(net, data.log, bits, paired, theta["matrix"], k == "check")
                for k in ("check", "past")
            }
    cases = l.targets(data, seed)
    for mode, plans in trees.items():
        reports[mode]["scores"] = {
            k: assessment(data.family, h, k, cases, group) for k, group in plans.items()
        }
    return reports


if __name__ == "__main__":
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    result = {seed: evaluate(sys.argv[1], seed) for seed in list(l.SEEDS)[:4]}
    print(
        json.dumps(
            {
                "seeds": result,
                "sampleFields": c.FIELDS,
                "expectedFields": ["H", "J", "checks", "net16"],
                "comparison": "matrix minus named control",
                "squaredFields": ["sum", "sumAtHalf", "countAtHalf"],
            },
            sort_keys=True,
            allow_nan=False,
        )
    )
