"""BITTERN. Pay for another intervention only if the actual readouts can benefit."""

import json
from fractions import Fraction as Q
from math import comb

import rtm_repair_memodaydory_nightjar as n
import torch

k = n.k
SEEDS = tuple(range(1844101, 1844105))
FEE = Q(1, 128)
SUPPORT = tuple((i, d) for d in (5, 6) for i in range(d + 1))
SIGNS = ((-1, -1), (-1, 1), (1, -1), (1, 1))
METHODS = (
    "posterior",
    "plugin",
    "majority",
    "selected",
    "exact",
    "contrast",
    "contrast_exact",
    "output",
    "removed",
    "base",
)
POLICIES = ("off", "always", "posterior", "own")
METRICS = ("now", "later", "both", "requests", "fix", "loss", "pooled", "net")
SCALE = 4 * 8**7


def collect(rng, theta):
    pi, u, v = (int(a * 8) for a in theta)
    a = torch.randint(8, (6, 1), generator=rng) < pi
    trial = torch.randint(8, (6, 5), generator=rng)
    return torch.where(a, trial < u, trial >= v).sum(-1).tolist()


def mass_table(W):
    mean = n.mean_parameters(W)
    full = [n.predictive(W, i, d) for i, d in SUPPORT]
    plug = [n.likelihood(mean, i, d) for i, d in SUPPORT]
    for law in (full, plug):
        for i in range(6):
            if any(law[i][h] != law[6 + i][h] + law[7 + i][h] for h in (0, 1)):
                raise ArithmeticError("branch masses do not sum to the original")
    return full, plug


def gap_rule(x, y):
    out = x.scores.clone()
    out[..., k.CONFLICT] -= y.scores[..., k.CONFLICT]
    return k.u.labels(out)


def frozen(stack, model, tables):
    p = [n.conditional(*row) for full, _ in tables for row in full]
    b = [n.conditional(*row) for _, plug in tables for row in plug]
    pred, err = n.predict(stack, model, p)
    pred["plugin"] = n.channel_rule(b)
    pred["majority"] = n.channel_rule([Q(i, d) for i, d in SUPPORT] * len(tables))
    weights = torch.tensor([[float(v), float(1 - v)] for v in p], dtype=k.DT)
    for name, direct in (("contrast", False), ("contrast_exact", True)):
        pair = [k.selected(stack, model, w, direct) for w in (weights, weights.flip(1))]
        pred[name] = gap_rule(*pair)
    return [
        {
            m: pred[m][:, j * 13 : j * 13 + 13, :].permute(1, 2, 0).tolist()
            for m in METHODS
        }
        for j in range(len(tables))
    ], err


def want(law, reads, i, s, fee=FEE):
    if s in (0, 3):
        return False
    gain = Q(0)
    for branch in (i + 6, i + 7):
        for h, weight in enumerate(law[branch]):
            truth = SIGNS[s][h]
            diff = reads[branch][s].count(truth) - reads[i][s].count(truth)
            gain += weight * diff
    return gain > 2 * fee * sum(law[i])


def plan(tables, readouts):
    full, plug = tables

    def mask(m):
        return tuple(
            tuple(
                want(plug if m == "plugin" else full, readouts[m], i, s)
                for s in range(4)
            )
            for i in range(6)
        )

    common = mask("posterior")
    return {
        m: {
            "off": ((False,) * 4,) * 6,
            "always": ((False, True, True, False),) * 6,
            "posterior": common,
            "own": mask(m),
        }
        for m in METHODS
    }


def truth_table(theta):
    # Scale exactly by the common probability denominator. The sixth response
    # is marginalized out on branches where the frozen plan does not ask.
    result = []
    for i in range(6):
        for j in (6 + i, 7 + i):
            term = n.likelihood(theta, *SUPPORT[j])
            for h, p in enumerate(term):
                m = p * comb(5, i) * 8**7
                if m.denominator != 1:
                    raise ValueError("expected probabilities on eighths")
                result.append((i, j, h, int(m)))
    if 4 * sum(m for _, _, _, m in result) != SCALE:
        raise ArithmeticError("incomplete law")
    return result


def metric(table, reads, mask):
    now = later = both = ask = fix = loss = 0
    for i, j, h, m in table:
        for s, signals in enumerate(SIGNS):
            correct = signals[h]
            before = reads[i][s]
            check = mask[i][s]
            out = reads[j][s] if check else before
            a = out[0] == correct
            b = out[1] == correct
            now += a * m
            later += b * m
            both += (a and b) * m
            ask += check * m
            if check:
                fix += ((a and before[0] != correct) + (b and before[1] != correct)) * m
                loss += (
                    (not a and before[0] == correct) + (not b and before[1] == correct)
                ) * m
    hit = Q(now + later, 2 * SCALE)
    return (
        Q(now, SCALE),
        Q(later, SCALE),
        Q(both, SCALE),
        Q(ask, SCALE),
        Q(fix, 2 * SCALE),
        Q(loss, 2 * SCALE),
        hit,
        hit - FEE * Q(ask, SCALE),
    )


def grade(theta, reads, policies):
    table = truth_table(theta)
    metrics = {}
    for name in METHODS:
        by_mode = {p: metric(table, reads[name], policies[name][p]) for p in POLICIES}
        for data in by_mode.values():
            if data[-2] - by_mode["off"][-2] != data[4] - data[5]:
                raise ArithmeticError("fix and loss accounting")
        metrics[name] = by_mode
    return metrics


def mean(xs):
    return sum(xs) / len(xs)


def summarize(cases):
    def row(samples, m, p):
        series = [vals[m][p] for vals in samples]
        return {
            label: mean(data)
            for label, data in zip(METRICS, zip(*series, strict=True), strict=True)
        }

    all_envs = list(zip(*cases, strict=True))
    env = [{m: {p: row(v, m, p) for p in POLICIES} for m in METHODS} for v in all_envs]
    avg = {
        m: {p: row([y for x in cases for y in x], m, p) for p in POLICIES}
        for m in METHODS
    }

    def compare(left, right, metric):
        lm, lp = left
        rm, rp = right
        counts = [t[lm][lp][metric] - t[rm][rp][metric] for t in env]
        return {
            "diff": mean(counts),
            "wins": sum(z > 0 for z in counts),
            "losses": sum(z < 0 for z in counts),
            "min_drop": (sum(counts) - max(counts)) / (len(counts) - 1),
        }

    controls = {
        m: {
            key: compare(("selected", "own"), (m, "own"), key)
            for key in ("pooled", "net", "both")
        }
        for m in (
            "exact",
            "output",
            "contrast_exact",
            "posterior",
            "plugin",
            "majority",
        )
    }
    policies = {
        m: {
            p: compare((m, "own"), (m, p), "net")
            for p in ("off", "posterior", "always")
        }
        for m in METHODS
    }
    return {"average": avg, "environments": env, "vs": controls, "own_vs": policies}


@torch.no_grad()
def evaluate():
    cases = []
    out = {"same": [], "shift": []}
    for seed in SEEDS:
        stack = k.t.make(seed)
        model = n.fit(stack, seed)
        rng = torch.Generator().manual_seed(seed + 300)
        train = [collect(rng, t) for t in n.GRID]
        tables = [mass_table(n.calibrate(counts)) for counts in train]
        pred, err = frozen(stack, model, tables)
        masks = [plan(x, y) for x, y in zip(tables, pred, strict=True)]
        disagreement = {}
        for left, right in (("selected", "exact"), ("contrast", "contrast_exact")):
            disagreement[left] = sum(row[left] != row[right] for row in pred)
        cases.append(
            {
                "seed": seed,
                "counts": train,
                "route": model.route,
                "err": err,
                "disagreement_environments": disagreement,
                "ask_at": [
                    {
                        m: [
                            [i, s]
                            for i, cs in enumerate(row[m]["own"])
                            for s, v in enumerate(cs)
                            if v
                        ]
                        for m in METHODS
                    }
                    for row in masks
                ],
            }
        )
        for scenario, runs in out.items():
            rows = []
            for (pi, u, v), reads, policy in zip(n.GRID, pred, masks, strict=True):
                theta = (pi if scenario == "same" else 1 - pi, u, v)
                rows.append(grade(theta, reads, policy))
            runs.append(rows)
    return {
        "fee": str(FEE),
        "cases": cases,
        "grid": n.GRID,
        "summary": {k0: summarize(c) for k0, c in out.items()},
    }


if __name__ == "__main__":
    k.t.setup()
    print(json.dumps(evaluate(), sort_keys=True, allow_nan=False, default=str))
