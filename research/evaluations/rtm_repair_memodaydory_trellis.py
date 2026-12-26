"""TRELLIS. Read after the actual instrument outcome and audit reversible writes."""

import json
import sys

import rtm_repair_memodaydory_keystone as k
import torch
from rtm_repair_memodaydory_canvas import az, b, g, m, y
from rtm_repair_memodaydory_keystone import c, n


def write(net, freq, theta):
    _, mem, cal, _ = b.inputs(net, freq)
    out = az.read(net, mem, cal, theta, "matrix")
    delta = az.s.materialize(az.s.factors(torch.cat((mem.x, cal), 1), theta, "matrix"))
    direction = az.s.next_query(net, mem, az.s.position(net, out.route)).direction
    return {
        "update": delta,
        "state": mem.previous.state + delta,
        "direction": direction,
        "first": out.first,
        "second": out.second,
        "raw": az.decode(out, theta).flatten(1) / 4,
    }


def estimates(freq, model, p):
    net = g.network(model["seed"])
    weights = {name: n.tensor(value) for name, value in model["weights"].items()}
    past = (freq, b.reflect(freq))
    sign = freq.new_tensor([-1, 1, -1, 1])
    snapshots = [write(net, x, weights["matrix"]) for x in (*past, *past)]
    effect = {}
    for key in snapshots[0]:
        u, v, x, z = [s[key] for s in snapshots]
        g.require(u.equal(x) and v.equal(z), "restoration")
        diff = (u != v).flatten(1).any(1)
        effect[key] = float(p[diff].sum())
    out = {}
    for i, z in enumerate(past):
        inputs = b.inputs(net, z)
        value = {
            key: y.apply(m.design(z, key), weights[key]) for key in ("six", "quadratic")
        }
        for key in (*m.ARMS, *k.CONTROLS):
            theta = weights[key if key in m.ARMS else "matrix"]
            value[key] = value["six"] + az.contrasts(*inputs, theta, key).flatten(1) / 4
        torch.testing.assert_close(
            value["matrix"], value["six"] + snapshots[i]["raw"], atol=0, rtol=0
        )
        for name, result in value.items():
            out.setdefault(name, []).append(result * sign if i else result)
    a, d = out["matrix"]
    mean, direction = (a + d) / 2, (a - d) / 2
    out["compiled"] = [mean + direction, mean - direction]
    for key in ("compiled", "exact", "literal"):
        for v, x in zip(out["matrix"], out[key], strict=True):
            torch.testing.assert_close(v, x, atol=1e-9, rtol=0)
    env = model["env"]
    for key, grid in (
        ("omitted", b.sources(env)),
        ("full", y.GRID),
        ("known", y.GRID[3 * env : 3 * env + 3]),
    ):
        x = k.posterior(freq, grid)
        out[key] = k.conditional(x, True)[2:]
    prior = k.reference(b.sources(env)).mean(0).expand(len(freq), 9)
    out["prior"] = k.conditional(prior, True)[2:]
    return out, effect


def two_read_cost(v, prob, truth, kind):
    positive, negative = v
    result = prob[:, None] * c.expected(positive, c.scores(truth[0], kind)) + (
        1 - prob[:, None]
    ) * c.expected(negative, c.scores(truth[1], kind))
    result[:, -1] -= 1 / 128
    return result


def different(plans, truth, p, kind):
    # Compare on the same held-out observation. Z and E come from the same event.
    a, b = plans
    m = a[0].size(0)
    ix = torch.arange(m).repeat_interleave(4)
    obs = torch.tensor([[0, 0], [0, 1], [1, 0], [1, 1]]).repeat(m, 1)
    cases = c.Cases(ix, None, obs, None)
    x = c.trace(a, cases)
    y = c.trace(b, cases)
    # Symmetry makes Z uniform given E, E has mean B in sign coding.
    w = p[ix] * (1 + (1 - 2 * obs[:, 1]) * truth[ix, 2]) / 4
    g.require(abs(float(w.sum()) - 1) < 1e-12, "weights")
    return [float(w[x[:, i] != y[:, i]].sum()) for i in (1, 0)]


def report(model, items):
    freq, p, truth = n.distribution(model["env"], items)
    outputs, effect = estimates(freq, model, p)
    prob = k.conditional(
        k.posterior(freq, y.GRID[3 * model["env"] : 3 * model["env"] + 3]), True
    )[0]
    scores = {}
    for kind in b.REQUESTS:
        plans = {
            key: [c.policy(v, kind) for v in values] for key, values in outputs.items()
        }
        for key in ("compiled", "exact", "literal"):
            g.require(
                all(
                    n.same(x, z)
                    for x, z in zip(plans["matrix"], plans[key], strict=True)
                ),
                "policy",
            )
        values = {
            key: two_read_cost(v, prob, outputs["known"], kind)
            for key, v in plans.items()
        }
        scores[kind] = {}
        for key, v in values.items():
            regret = values["known"][:, -1] - v[:, -1]
            g.require(float(regret.min()) >= -2e-12, "bound")
            scores[kind][key] = {
                "expected": (p @ v).tolist(),
                "loss": float(p @ regret),
                "change": different(plans[key], truth, p, kind),
            }
    return {
        "env": model["env"],
        "initial": model["initial"],
        "effect": effect,
        "scores": scores,
    }


@torch.inference_mode()
def study(path):
    with open(path) as fp:
        models = json.load(fp)
    items = n.histories()
    return {
        "seeds": {idx: report(v, items) for idx, v in models.items()},
        "fields": ["H", "J", "probe", "net"],
        "change": ["action", "answer"],
    }


if __name__ == "__main__":
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    print(json.dumps(study(sys.argv[1]), sort_keys=True, allow_nan=False))
