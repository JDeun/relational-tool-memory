"""KEYSTONE. Decide when to buy a single controlled verification before a new tool."""

import json
import sys
from typing import NamedTuple

import rtm_repair_memodaydory_magnet as m
import rtm_repair_memodaydory_northing as n
import torch
from rtm_repair_memodaydory_magnet import b, g, y
from rtm_repair_memodaydory_northing import c

EXACT = ("known", "full", "omitted", "prior")
CONTROLS = ("exact", "literal", "remove", "reverse", "noFeedback")
MODES = ("never", "always", "select")


class Plan(NamedTuple):
    direct: tuple
    positive: tuple
    negative: tuple
    buy: torch.Tensor


def reference(levels):
    d = (1 - 2 * levels[:, 0]) * levels[:, 2]
    return m.cross(y.moments(levels), d)


def posterior(freq, levels):
    table = y.table(levels)
    kernel = table.log().masked_fill(table == 0, -1e6)
    return (freq @ kernel.T).softmax(1) @ reference(levels)


def estimates(freq, model):
    env = model["env"]
    weights = {arm: n.tensor(raw) for arm, raw in model["weights"].items()}
    z, sign = m.orient(freq)
    inputs = b.inputs(g.network(model["seed"]), z)
    rows = {
        key: y.apply(m.design(z, key), weights[key]) * sign
        for key in ("six", "four", "quadratic")
    }
    for key in (*m.ARMS, *CONTROLS):
        theta = weights[key if key in m.ARMS else "matrix"]
        rows[key] = rows["six"] + sign * m.forward(inputs, theta, key) / 4
    for key in ("exact", "literal"):
        torch.testing.assert_close(rows[key], rows["matrix"], atol=1e-9, rtol=0)
    x = rows["matrix"]
    independent = x[:, :4] * x[:, 4:5]
    rows["independent"] = torch.cat((x[:, :5], independent), 1)
    rows["opposite"] = torch.cat((x[:, :5], 2 * independent - x[:, 5:]), 1)
    # Keep the proposed relationship fixed, remove or reverse the instrument evidence.
    rows["full"] = posterior(freq, y.GRID)
    rows["omitted"] = posterior(freq, b.sources(env))
    rows["prior"] = reference(b.sources(env)).mean(0).expand_as(x)
    rows["known"] = posterior(freq, y.GRID[3 * env : 3 * env + 3])
    return rows


def conditional(x, exact):
    values = x[:, :4]
    d = x[:, 4]
    limit = 1.0 if exact else 0.999999
    d = d.clamp(-limit, limit)
    plus = (1 + d) / 2

    def branch(polarity):
        denom = 1 + polarity * d
        return (values + polarity * x[:, 5:]) / denom[:, None].clamp_min(1e-14)

    return plus, values, branch(1), branch(-1)


def choose(x, kind, exact=False):
    prob, base, yes, no = conditional(x, exact)

    def solve(z):
        plan = c.policy(z, kind)
        expected = c.expected(plan, c.scores(z, kind))[:, -1]
        return plan, expected

    direct, cost = solve(base)
    good, a = solve(yes)
    bad, d = solve(no)
    buy = prob * a + (1 - prob) * d - 1 / 128 > cost + 1e-12
    return Plan(direct, good, bad, buy)


def plans(estimates, kind):
    out = {key: choose(x, kind, key in EXACT) for key, x in estimates.items()}
    for key in ("exact", "literal"):
        g.require(
            out[key].buy.equal(out["matrix"].buy)
            and all(
                n.same(v, w)
                for v, w in zip(out[key][:3], out["matrix"][:3], strict=True)
            ),
            "projection",
        )
    return out


def score(strategy, truth, kind):
    prob, base, yes, no = conditional(truth, True)
    direct = c.expected(strategy.direct, c.scores(base, kind))
    plus = c.expected(strategy.positive, c.scores(yes, kind))
    minus = c.expected(strategy.negative, c.scores(no, kind))
    paid = prob[:, None] * plus + (1 - prob[:, None]) * minus
    paid[:, -1] -= 1 / 128
    return {
        "never": direct,
        "always": paid,
        "select": torch.where(strategy.buy[:, None], paid, direct),
    }


def summarize(plan, ev, bound, p):
    row = {}
    delta = ev["always"][:, -1] - ev["never"][:, -1]
    for key, v in ev.items():
        loss = bound[:, -1] - v[:, -1]
        g.require(float(loss.min()) >= -2e-11, "information ceiling")
        row[key] = {"expected": (p @ v).tolist(), "loss": float(p @ loss)}
    row["buy"] = float(p[plan.buy].sum())
    row["help"] = float(p[plan.buy & (delta > 1e-12)].sum())
    row["harm"] = float(p[plan.buy & (delta < -1e-12)].sum())
    row["missed"] = float(p[(~plan.buy) & (delta > 1e-12)].sum())
    return row


def report(model, items):
    freq, p, truth = n.distribution(model["env"], items)
    predictions = estimates(freq, model)
    oracle = predictions["known"]
    torch.testing.assert_close(oracle[:, :4], truth, atol=1e-12, rtol=0)
    rows = {}
    for kind in b.REQUESTS:
        strategies = plans(predictions, kind)
        scores = {key: score(v, oracle, kind) for key, v in strategies.items()}
        ceiling = scores["known"]["select"]
        rows[kind] = {
            key: summarize(plan, scores[key], ceiling, p)
            for key, plan in strategies.items()
        }
    return {"env": model["env"], "initial": model["initial"], "scores": rows}


@torch.inference_mode()
def study(path):
    with open(path) as fp:
        models = json.load(fp)
    items = n.histories()
    return {
        "seeds": {k: report(v, items) for k, v in models.items()},
        "fields": ["H", "J", "final_checks", "net_after_both_costs"],
    }


if __name__ == "__main__":
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    print(json.dumps(study(sys.argv[1]), sort_keys=True, allow_nan=False))
