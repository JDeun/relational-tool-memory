"""GANSEY. Integrate calibrated sparse reads over every possible histogram."""

import json
import sys
from itertools import combinations_with_replacement
from math import factorial, prod

import rtm_repair_memodaydory_lunette as l
import torch
from rtm_repair_memodaydory_lunette import az, c, g, k, y


def cases():
    freq = []
    factors = []
    for sample in combinations_with_replacement(range(6), 8):
        row = [sample.count(i) for i in range(6)]
        freq.append(row)
        factors.append(factorial(8) // prod(factorial(x) for x in row))
    freq = torch.tensor(freq, dtype=g.DT)
    joint = (
        (y.table(y.GRID)[None] ** freq[:, None, :]).prod(-1)
        * freq.new_tensor(factors)[:, None]
        / 45
    )
    g.require(bool((joint.sum(0) - 1 / 45).abs().max() < 1e-12), "mixture")
    p = joint.sum(1)
    truth = joint @ y.moments(y.GRID) / p[:, None]
    torch.testing.assert_close(truth, y.posterior(freq), atol=1e-12, rtol=0)
    return freq, p, truth


def adjustment(net, freq, weights, mode):
    x, cal = k.features(freq)
    mem = g.memory(net, x) if mode != "nonlinear" else None
    key = mode if mode in y.KEYS else "matrix"
    if mode == "nonlinear":
        out = az.s.direct(torch.cat((x, cal), 1), weights["residual.nonlinear"])
        theta = weights["residual.nonlinear"]
        route = az.s.redirect(out, cal, theta, mode)
        features = torch.cat((out, route[:, None], torch.ones_like(route[:, None])), 1)
        return (features @ theta[76:].view(10, 4)) / 4
    return (
        az.contrasts(net, mem, cal, freq, weights["residual." + key], mode).flatten(1)
        / 4
    )


def masked(net, freq, weights, mode, base, gap, settings):
    alpha = settings["alpha"]
    mask = l.include(gap, alpha, settings["limit"])
    result = base.clone()
    if mask.any():
        result[mask] += alpha * adjustment(net, freq[mask], weights, mode)
    return result, mask


def same(plan, other):
    return all(x.equal(z) for x, z in zip(plan, other, strict=True))


def report(seed, fit, inputs):
    freq, p, truth = inputs
    weights = {m: torch.tensor(x, dtype=g.DT) for m, x in fit["params"].items()}
    net = g.network(seed)
    base = y.apply(y.empirical(freq), weights["ridge"])
    six = y.apply(freq / 8, weights["six"])
    all_rows = torch.ones(len(freq), dtype=torch.bool)
    none = ~all_rows
    rows = {}
    for kind in c.KINDS:
        gap = l.margin(base, kind)
        methods = {
            "ridge": (base, none),
            "population": (truth, none),
            "six": (six, none),
        }
        for mode in (*y.KEYS, "exact", "reverse", "remove", "noFeedback"):
            key = mode if mode in y.KEYS else "matrix"
            options = fit["selection"][key][kind]
            full = adjustment(net, freq, weights, mode)
            methods["full." + mode] = (base + full, all_rows)
            for task, settings in options.items():
                estimate, mask = masked(net, freq, weights, mode, base, gap, settings)
                dense = base + mask[:, None] * settings["alpha"] * full
                torch.testing.assert_close(estimate, dense, rtol=0, atol=1e-9)
                g.require(
                    same(c.policy(estimate, kind), c.policy(dense, kind)),
                    "dense discrepancy",
                )
                methods[task + "." + mode] = (estimate, mask)
        plans = {m: c.policy(v, kind) for m, (v, _) in methods.items()}
        for name in ("full", "gate", "constant"):
            g.require(
                same(plans[name + ".exact"], plans[name + ".matrix"]), "projection"
            )
        payoff = c.scores(truth, kind)
        bound = c.expected(plans["population"], payoff)
        baseline = c.expected(plans["ridge"], payoff)
        summary = {}
        for m, plan in plans.items():
            ev = c.expected(plan, payoff)
            loss = bound[:, -1] - ev[:, -1]
            g.require(bool(loss.min() > -2e-12), "ceiling")
            diff = ev[:, -1] - baseline[:, -1]
            mask = methods[m][1]
            summary[m] = {
                "expected": (p @ ev).tolist(),
                "regret": float(p @ loss),
                "active": float(p[mask].sum()),
                "rows": int(mask.sum()),
                "better": float(p[diff > 1e-12].sum()),
                "worse": float(p[diff < -1e-12].sum()),
            }
        rows[kind] = summary
    return rows


@torch.inference_mode()
def study(path):
    with open(path) as fp:
        fit = json.load(fp)
    inputs = cases()
    return {
        "seeds": {i: report(i, fit[str(i)], inputs) for i in l.SEEDS},
        "histograms": len(inputs[0]),
        "values": ["H", "J", "checks", "net"],
        "forms": {kind: len(l.forms(kind)) for kind in c.KINDS},
    }


if __name__ == "__main__":
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    print(json.dumps(study(sys.argv[1]), sort_keys=True, allow_nan=False))
