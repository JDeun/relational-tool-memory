"""RHEA. Learn a calibration prior, plan paid probes, then read the terminal belief."""

import json
from fractions import Fraction as Q
from itertools import product
from math import comb

import rtm_repair_memodaydory_blackcap as b
import rtm_repair_memodaydory_teal as e
import torch

DEVICES = ((Q(2, 3), Q(3, 5), Q(4, 5)), (Q(1, 4), Q(5, 6), Q(2, 3)))
FEE = Q(1, 64)
MODES = ("adaptive", "uncalibrated", "static", "forced", "target", "greedy", "oracle")
SEEDS = range(1850101, 1850105)
WORLD = {
    (i, j): world
    for i, env in enumerate(DEVICES)
    for j, world in b.devices(env).items()
}


def count_mass(p, i):
    return comb(2, i) * p**i * (1 - p) ** (2 - i)


def calibrate(a, c):
    return tuple(count_mass(u, a) * count_mass(1 - v, c) for _, u, v in DEVICES)


def belief(worlds, weights, k):
    """One shared environment across five independent conditional reports."""
    mass = b.prior(worlds, 5, k)
    return tuple(
        m * 2 * weights[label[0]] / sum(weights)
        for label, pair in zip(
            worlds, zip(mass[::2], mass[1::2], strict=True), strict=True
        )
        for m in pair
    )


def terminal(worlds, node, mass):
    if isinstance(node, str):
        p = sum(mass[::2]) / sum(mass)
        if node != ("a" if p >= Q(1, 2) else "b"):
            raise ArithmeticError("decision differs from terminal posterior")
        yield p
        return
    info, yes, no = node
    for child, current in zip(
        (yes, no), b.split(mass, b.rates(worlds, info["choice"])), strict=True
    ):
        yield from terminal(worlds, child, current)


def plan(weights, mode, probs, budget=3):
    worlds = {k: v for k, v in WORLD.items() if mode != "static" or k[1] == "00"}
    if mode == "uncalibrated":
        weights = (1, 1)
    solve = b.planner(worlds, mode if mode in b.MODES else "adaptive", FEE)
    roots = [belief(worlds, weights, k) for k in range(6)]
    if sum(map(sum, roots)) != 1:
        raise ArithmeticError("invalid predictive mass")
    paths = [solve(q, budget) for q in roots]
    solve.cache_clear()
    if mode == "adaptive":
        for q, (_, node) in zip(roots, paths, strict=True):
            probs.extend(terminal(worlds, node, q))
    return [t for _, t in paths], (1 + sum(v for v, _ in paths)) / 2


METRICS = ("net", "hit", "probes", "mixed", "T", "A", "B")


def evaluate():
    probs = []
    priors = [calibrate(a, c) for a, c in product(range(3), repeat=2)]
    if tuple(map(sum, zip(*priors, strict=True))) != (1, 1):
        raise ArithmeticError("wrong training probabilities")
    schedules = {}
    for mode in MODES:
        keys = priors if mode != "oracle" else [(1, 0), (0, 1)]
        schedules[mode] = {q: plan(q, mode, probs) for q in keys}
    scores = {}
    for mode, plans in schedules.items():
        result = {}
        for (i, w), world in WORLD.items():
            rows = []
            for q, (trees, _) in plans.items():
                if q[i]:
                    rows.append((q[i], b.check_world(world, trees, 5, FEE)))
            result[f"{i}/{w}"] = {
                m: sum(q * row[m] for q, row in rows) for m in METRICS
            }
        avg = {m: sum(d[m] for d in result.values()) / len(result) for m in METRICS}
        if mode in ("oracle", "adaptive", "target", "forced", "greedy"):
            expected = sum(sum(q) * v / 2 for q, (_, v) in plans.items())
            if expected != avg["net"]:
                raise ArithmeticError("forward policy evaluation failed")
        scores[mode] = {"by_world": result, "mean": avg}
    if scores["oracle"]["mean"]["net"] < scores["adaptive"]["mean"]["net"]:
        raise ArithmeticError("invalid upper bound")
    for name, d in scores.items():
        gaps = [
            scores["adaptive"]["by_world"][k]["net"] - row["net"]
            for k, row in d["by_world"].items()
        ]
        d["adaptive_advantage"] = {
            "min": min(gaps),
            "leave_one": (sum(gaps) - max(gaps)) / (len(gaps) - 1),
            "wins": sum(v > 0 for v in gaps),
            "losses": sum(v < 0 for v in gaps),
        }
        if name != "oracle" and sum(gaps) < 0:
            raise ArithmeticError("domination violates Bayes objective")
    return scores, probs


def audit(seed, probs):
    stack = e.w.k.t.make(seed)
    net = stack.nets[-1]
    x = stack.ctx.net.w["model.embed_tokens.weight"][[13, 14]]
    labels = e.w.k.u.SIGNS[e.w.k.CONFLICT, 0]
    bit = (x @ e.fit(x, labels)).sign()
    half = Q(1, 2)
    eligible = [p for p in probs if p != half]
    ts = torch.tensor([float(p - half) for p in eligible], dtype=e.DT)
    ref = torch.tensor([1.0 if p > half else -1.0 for p in eligible], dtype=e.DT)
    out = {}
    for token in (9, 10, 11):
        prefix = e.w.advance(stack, token)
        for tick in (0, 1):
            y = e.origin(prefix, tick)
            # Fixed-prefix control only. The treatment uses the current y.
            fixed = e.read(net, e.origin(stack, tick))
            values = e.scores(net, y, ts[:, None] * bit, fixed)
            out[f"{token}/{tick}"] = e.audit(values, ref[:, None] * labels)
    return out


def main():
    e.w.k.t.setup()
    scores, probs = evaluate()
    tests = {str(s): audit(s, probs) for s in SEEDS}
    ok = all(
        r["actual_fail"] == 0 and r["direct_fail"] == 0
        for seed in tests.values()
        for r in seed.values()
    )
    return {
        "scores": scores,
        "terminals": len(probs),
        "ties": probs.count(Q(1, 2)),
        "distinct": len(set(probs)),
        "reads": tests,
        "all_match": ok,
        "calibration_reports": 4,
        "extra_fee": FEE,
    }


if __name__ == "__main__":
    with torch.no_grad():
        print(json.dumps(main(), sort_keys=True, allow_nan=False, default=str))
