"""SEAWAY. Pay for calibration once per context, then query 16 independent tools."""

import json
import sys

import rtm_repair_memodaydory_forepeak as p
import rtm_repair_memodaydory_topsail as s
import torch
from rtm_repair_memodaydory_topsail import c, f, g


def plans(w, q, k):
    out = {key: p.policy(w[key], q, k) for key in s.METHODS}
    g.require(
        all(x.equal(y) for x, y in zip(out["matrix"], out["exact"])),
        "Exact disagreement",
    )
    return out


def policies(w, signal, h):
    hazards = {str(m): p.estimate(signal[:, :m]) for m in p.BUDGETS}
    hazards["blind"] = torch.zeros_like(h)
    hazards["known"] = h
    return {name: {k: plans(w, q, k) for k in f.KINDS} for name, q in hazards.items()}


def repair(weights, signal, n=32):
    edit = signal[:, :4].clone()

    def snapshot():
        h = p.estimate(edit)
        out = {"belief": h[:, None]}
        for k in f.KINDS:
            plan = p.policy(weights, h, k)
            out[k + "First"] = plan.actions[:, :1]
            out[k + "Tree"] = torch.cat(plan, 1)
        return out

    def toggle():
        edit[:n, 0] = ~edit[:n, 0]
        return snapshot()

    initial = snapshot()
    changed = toggle()
    reverted = toggle()
    replay = toggle()
    counts = {}
    for key, x in initial.items():
        y = changed[key]
        g.require(x.equal(reverted[key]) and y.equal(replay[key]), "Correction")
        g.require(x[n:].equal(y[n:]), "Unrelated")
        counts[key] = int((x != y).any(1).sum())
    return counts


def score(plans, truth, h, cases, k, budget, control):
    row = {}
    for method, policy in plans.items():
        trace = c.responses(policy, k, cases, False)
        records = c.record(trace, control)
        values = (1 - h[:, None]) * f.expect(policy, truth, k) + h[:, None] * f.expect(
            policy, truth, k, True
        )
        mean = values.mean(0).tolist()
        totals = records.sum(0).tolist()
        row[method] = {
            "expected": mean,
            "sample": totals,
            "net16": mean[3] - budget * f.COST / 16,
        }
        if method in s.PRIMARY:
            row[method]["byHazard"] = [
                records[h[cases.index] == j].sum(0).tolist() for j in p.GRID
            ]
    return row


@torch.no_grad()
def measure(path, seed):
    truth = g.families(seed, 512, 512)
    history = g.history(g.collect(truth, 64, seed * 100 + 64))
    w = s.weights(g.network(seed), c.trained(path, seed), history)
    h, signal = p.generate(seed, len(truth))
    policies_by_size = policies(w, signal, h)
    restored = repair(w["matrix"], signal)
    test = c.draws(truth, seed)
    rng = torch.Generator().manual_seed(seed * 100 + 66)
    d = torch.randint(0, 8, test.target.shape, generator=rng)
    cases = s.shock(test, h[test.index] * 8, d)
    result = {}
    ref = {
        k: c.responses(policies_by_size["4"][k]["matrix"], k, cases, False)
        for k in f.KINDS
    }
    for name, group in policies_by_size.items():
        m = int(name) if name.isdigit() else 0
        result[name] = {
            k: score(group[k], truth, h, cases, k, m, ref[k]) for k in f.KINDS
        }
    return {"restoration": restored, "trials": result}


if __name__ == "__main__":
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    result = {seed: measure(sys.argv[1], seed) for seed in p.SEEDS}
    print(
        json.dumps(
            {
                "sampleFields": c.FIELDS,
                "expectedFields": ["H", "J", "checks", "net"],
                "seeds": result,
                "comparison": "matrix with 4 calibrations minus named method",
            },
            sort_keys=True,
            allow_nan=False,
        )
    )
