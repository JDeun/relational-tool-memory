"""STONECURLEW. Buy a repeat on a shared device or a fresh independent check."""

import json
from collections import Counter
from functools import cache
from math import comb

import rtm_repair_memodaydory_groundjay as j
import torch
from rtm_repair_memodaydory_groundjay import c, w

SEEDS = range(7102501, 7102513)
ZERO = (0, 0, 0, 0)
PRICES = (1.0, 2.0)
FIXED = [(x, y) for x in range(7) for y in range(7 - x)]


@cache
def L(state):
    a, b, d, e = state
    return j.likelihood(a, b, 1 / 16) * j.likelihood(d, e, 0.0)


def children(state, device):
    for sign in (0, 1):
        k = 2 * device + sign
        yield (*state[:k], state[k] + 1, *state[k + 1 :])


def planning(refs, prior, frame, table):
    projections = [j.fold(d, frame, table, prior) for d in refs]

    @cache
    def terminal(state):
        likelihood = L(state)
        p = j.posterior(prior, likelihood)[j.POSITIVE].sum().item()
        left, right = (j.score(x, likelihood).abs().mean().item() for x in projections)
        return 256 * (1 + p * left + (1 - p) * right)

    @cache
    def plan(state, allowed, price):
        best = terminal(state)
        action = None
        if sum(state) == 6:
            return best, action
        for which in allowed:
            a, b = children(state, which)
            pos = (prior @ L(a)[j.IDX]) / (prior @ L(state)[j.IDX])
            assert (L(a) + L(b) - L(state)).abs().max() < 1e-12
            u = plan(a, allowed, price)[0]
            v = plan(b, allowed, price)[0]
            val = pos.item() * u + (1 - pos.item()) * v - (0.5 if which == 0 else price)
            if val > best:
                best = val
                action = which
        return best, action

    return plan


def strategy(plan, options, price):
    leaves = Counter()

    def follow(state):
        _, which = plan(state, options, price)
        if which is None:
            leaves[state] += 1
        else:
            for nxt in children(state, which):
                follow(nxt)

    follow(ZERO)
    return leaves


def fixed(local, fresh):
    return {
        (a, local - a, b, fresh - b): comb(local, a) * comb(fresh, b)
        for a in range(local + 1)
        for b in range(fresh + 1)
    }


def policies(plan, price):
    rules = {f"{a}+{b}": fixed(a, b) for a, b in FIXED}
    for name, allowed in [("both", (0, 1)), ("local", (0,)), ("fresh", (1,))]:
        rules[name] = strategy(plan, allowed, price)
    return rules


def count_all(batch, truth):
    states = list(dict.fromkeys(s for x, y in FIXED for s in fixed(x, y)))
    odds = torch.stack([L(state) for state in states])
    m, v = batch
    assert (m @ odds.T > 0).all()
    ok = (v @ odds.T > 0) == truth.y[:, None]
    hits = ok.sum(0).tolist()
    pairs = ok.reshape(-1, 2, len(states)).all(1).sum(0).tolist()
    return dict(zip(states, zip(hits, pairs, strict=True), strict=True))


def integrate(leaves, counts, k, price):
    mass = hits = pairs = local = fresh = 0.0
    for state, num in leaves.items():
        prob = num * L(state)[int(k > 0)].item()
        mass += prob
        local += prob * sum(state[:2])
        fresh += prob * sum(state[2:])
        hit, pair = counts[state]
        hits += prob * hit
        pairs += prob * pair
    assert abs(mass - 1) < 1e-10 and local + fresh < 6 + 1e-10
    cost = 0.5 * local + price * fresh
    return {
        "hits": hits,
        "pairs": pairs,
        "local": local,
        "fresh": fresh,
        "cost": cost,
        "net": hits - cost,
    }


def trial(seed):
    axes, frame, table, _ = w.train(seed, 35)
    refs = j.reference(seed, axes)
    result = {}
    for i, label in enumerate(c.LABELS):
        prior, open_test = j.setup(seed, i, axes, frame, table)
        planner = planning(refs, prior, frame, table)
        plans = {price: policies(planner, price) for price in PRICES}
        data, truth = open_test()
        counts = count_all(j.fold(data, frame, table, prior), truth)
        k = c.LAWS[i][-1]
        result[label] = {
            str(int(price)): {
                name: integrate(leaves, counts, k, price)
                for name, leaves in rules.items()
            }
            for price, rules in plans.items()
        }
    return result


def study(seeds=SEEDS):
    trials = [trial(seed) for seed in seeds]
    laws = j.pool(trials, [1 / len(seeds)] * len(seeds))
    mix = j.pool([laws[n] for n in c.LABELS], c.PRIOR.tolist())
    comparisons = {}
    for price, rows in mix.items():
        checks = {}
        for key in rows:
            if key == "both":
                continue
            deltas = [
                sum(
                    float(p)
                    * (r[label][price]["both"]["net"] - r[label][price][key]["net"])
                    for label, p in zip(c.LABELS, c.PRIOR, strict=True)
                )
                for r in trials
            ]
            diff = rows["both"]["net"] - rows[key]["net"]
            assert abs(sum(deltas) / len(deltas) - diff) < 1e-9
            checks[key] = {
                "mean_delta": diff,
                "wins": sum(d > 0 for d in deltas),
                "min_leave": (sum(deltas) - max(deltas)) / (len(deltas) - 1),
            }
        comparisons[price] = checks
    return {
        "weighted": mix,
        "laws": laws,
        "comparisons": comparisons,
        "passes": {
            p: all(cmp["mean_delta"] > 0 for cmp in z.values())
            for p, z in comparisons.items()
        },
        "seeds": list(seeds),
    }


if __name__ == "__main__":
    print(json.dumps(study(), sort_keys=True, separators=(",", ":")))
