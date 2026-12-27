"""GROUNDJAY: plan calibration before the test, integrate over every report path."""

import json
from collections import Counter
from functools import cache

import rtm_repair_memodaydory_woodcreeper as c
import torch
from rtm_repair_memodaydory_woodcreeper import g, t, w

SEEDS = range(7101901, 7101913)
SIZES = range(7)
HORIZON = 512
PRICE = 0.5
CHANNELS = {"independent": 0.0, "shared": 1 / 16}
IDX = (c.K > 0).long()
CNEG = torch.tensor([a < 0 for a, _, _ in c.LAWS])
POSITIVE = torch.tensor([a * b > 0 for a, b, _ in c.LAWS])


def likelihood(a, b, f):
    # Integrate a fixed reader orientation once for the entire path.
    q = (1 / 8 - f) / (1 - 2 * f)
    left = (1 - q) ** a * q**b
    right = q**a * (1 - q) ** b
    return torch.tensor(
        [f * left + (1 - f) * right, (1 - f) * left + f * right], dtype=g.D
    )


def fold(data, frame, table, belief):
    # Two columns for the mass or signed moment before reading K.
    like, z = w.evidence(data, frame)
    natural = table[1][w.a.cell(data.history), 0, 0]
    m = like.new_zeros(len(like), 2)
    v = torch.zeros_like(m)
    for j, (choice, meaning, device) in enumerate(c.LAWS):
        for src in (-1, 1):
            style = int(src * meaning > 0)
            p = like[:, style] * belief[j] * (1 + choice * src * natural) / 2
            m[:, int(device > 0)] += p
            v[:, int(device > 0)] += p * z[:, int(src > 0), style]
    return m, v


def posterior(belief, L):
    wts = belief * L[IDX]
    return wts / wts.sum()


def score(coefs, L):
    mass, vote = coefs
    return (vote @ L) / (mass @ L)


def reference(seed, axes):
    return [
        t.world(seed + 1800000 + 2000 * i, 512, a)[0]
        for i, a in enumerate([axes, axes.flip(0)])
    ]


def planning(refs, belief, frame, table, f, horizon=HORIZON, price=PRICE):
    projections = [fold(d, frame, table, belief) for d in refs]

    @cache
    def plan(a, b, kind):
        L = likelihood(a, b, f)
        post = posterior(belief, L)
        if kind == "c":
            goal = post[CNEG].sum().item()
            reward = max(goal, 1 - goal)
        else:
            assert kind == "task"
            mix = post[POSITIVE].sum().item()
            expectations = [score(cols, L).abs().mean().item() for cols in projections]
            reward = (1 + mix * expectations[0] + (1 - mix) * expectations[1]) / 2
        stop = horizon * reward
        if a + b == 6:
            return stop, False
        positive = likelihood(a + 1, b, f)
        negative = likelihood(a, b + 1, f)
        assert (positive + negative - L).abs().max() < g.TOL
        p = (belief @ positive[IDX]) / (belief @ L[IDX])
        yes = plan(a + 1, b, kind)[0]
        no = plan(a, b + 1, kind)[0]
        more = p.item() * yes + (1 - p.item()) * no - price
        return (more, True) if more > stop else (stop, False)

    return plan


def paths(choose):
    leaves = Counter()

    def visit(a, b):
        if a + b == 6 or not choose(a, b):
            leaves[a, b] += 1
        else:
            visit(a + 1, b)
            visit(a, b + 1)

    visit(0, 0)
    return leaves


def schedules(plan):
    return {
        **{str(n): paths(lambda a, b, n=n: a + b < n) for n in SIZES},
        **{k: paths(lambda a, b, k=k: plan(a, b, k)[1]) for k in ("c", "task")},
    }


def ends(f, belief, frame, table, data, truth):
    batch = fold(data, frame, table, belief)
    rows = {}
    err = 0.0
    for n in SIZES:
        for a in range(n + 1):
            b = n - a
            L = likelihood(a, b, f)
            q = score(batch, L)
            prior = posterior(belief, L)
            direct = c.decision(data, frame, table, prior)
            raw = direct.vote[:, 0].sum(1)
            gap = (raw - q).abs().max().item()
            assert gap < g.TOL and torch.equal(q > 0, raw > 0)
            err = max(err, gap)
            ok = (q > 0) == truth.y
            rows[a, b] = int(ok.sum()), int(ok.view(-1, 2).all(1).sum())
    return rows, err


def integrate(leaves, f, k, rows):
    total = hits = pairs = cost = 0.0
    for (a, b), count in leaves.items():
        prob = count * likelihood(a, b, f)[int(k > 0)].item()
        hit, pair = rows[a, b]
        total += prob
        hits += prob * hit
        pairs += prob * pair
        cost += prob * (a + b)
    assert abs(total - 1) < g.TOL
    return {"hits": hits, "pairs": pairs, "checks": cost, "net": hits - PRICE * cost}


def setup(seed, j, axes, frame, table):
    choice, meaning, device = c.LAWS[j]
    base = seed + 1100000 + j * 40000
    assignment = axes if choice * meaning > 0 else axes.flip(0)
    plain, _, _ = t.world(base, 48, assignment)
    act = c.s.forced(axes, meaning * device, base + 2000, 16)
    left, right = c.s.evidence(plain, act, frame, table)
    ordinary = left.repeat_interleave(2, 1)
    requested = right[:, [int(e * k < 0) for _, e, k in c.LAWS]]
    belief = c.s.posterior(torch.cat([ordinary, requested]), c.PRIOR)

    def open_test():
        data, _, truth = t.world(base + 4000, 256, assignment, True)
        if choice < 0:
            truth = truth._replace(y=truth.y ^ truth.conflict, source=-truth.source)
        return data, truth

    return belief, open_test


def trial(seed):
    axes, frame, table, _ = w.train(seed, 35)
    refs = reference(seed, axes)
    out = {}
    error = 0.0
    for j, label in enumerate(c.LABELS):
        prior, open_test = setup(seed, j, axes, frame, table)
        plans = {
            f: schedules(planning(refs, prior, frame, table, f))
            for f in CHANNELS.values()
        }
        data, truth = open_test()
        outputs = {}
        for f in CHANNELS.values():
            outputs[f], gap = ends(f, prior, frame, table, data, truth)
            error = max(error, gap)
        scenario = {}
        for name, f in CHANNELS.items():
            k = c.LAWS[j][-1]
            scenario[name] = {
                tactic: integrate(leaves, f, k, outputs[f])
                for tactic, leaves in plans[f].items()
            }
            if f:
                for tactic in ("task", "c", "6"):
                    scenario[name]["naive_" + tactic] = integrate(
                        plans[0.0][tactic], f, k, outputs[0.0]
                    )
        out[label] = scenario
    return out, error


def pool(rows, weights):
    if isinstance(rows[0], dict):
        return {k: pool([r[k] for r in rows], weights) for k in rows[0]}
    return sum(p * r for p, r in zip(weights, rows, strict=True))


def report(trials):
    bylaw = pool(trials, [1 / len(trials)] * len(trials))
    mix = pool([bylaw[label] for label in c.LABELS], c.PRIOR.tolist())
    comparisons = {}
    for name, row in mix.items():
        controls = [str(i) for i in SIZES] + ["c"]
        comparisons[name] = {}
        for key in controls:
            deltas = [
                sum(
                    p * (law[name]["task"]["net"] - law[name][key]["net"])
                    for p, law in zip(c.PRIOR.tolist(), t.values(), strict=True)
                )
                for t in trials
            ]
            assert (
                abs(row["task"]["net"] - row[key]["net"] - sum(deltas) / len(deltas))
                < g.TOL
            )
            comparisons[name][key] = {
                "wins": sum(d > 0 for d in deltas),
                "min_leave": (sum(deltas) - max(deltas)) / (len(deltas) - 1),
                "per_wiring": deltas,
            }
    return {
        "weighted": mix,
        "laws": bylaw,
        "comparisons": comparisons,
        "passes": all(
            row["task"]["net"] > max(row[k]["net"] for k in controls)
            for row in mix.values()
        ),
    }


def study(seeds=SEEDS):
    trials, errors = zip(*(trial(seed) for seed in seeds), strict=True)
    return {**report(trials), "seeds": list(seeds), "max_error": max(errors)}


if __name__ == "__main__":
    print(json.dumps(study(), sort_keys=True, separators=(",", ":")))
