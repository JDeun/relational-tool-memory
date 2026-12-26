"""NORTHING. Test frozen trust decisions in each excluded environment."""

import json
import sys
from itertools import combinations_with_replacement
from math import factorial, prod

import rtm_repair_memodaydory_cygnus as b
import torch
from rtm_repair_memodaydory_cygnus import az, c, g, l, y
from rtm_repair_memodaydory_gansey import same

PRIMARY = "before.matrix"
CONTROLS = ("exact", "literal", "remove", "reverse", "noFeedback")


def histories():
    counts = []
    mult = []
    for sample in combinations_with_replacement(range(6), 8):
        row = [sample.count(i) for i in range(6)]
        counts.append(row)
        mult.append(factorial(8) // prod(factorial(x) for x in row))
    return torch.tensor(counts, dtype=g.DT), torch.tensor(mult, dtype=g.DT)


def distribution(env, items):
    freq, mult = items
    trial = y.GRID[3 * env : 3 * env + 3]
    mass = (y.table(trial)[None] ** freq[:, None]).prod(-1) * mult[:, None] / 3
    p = mass.sum(1)
    ok = p > 0
    truth = mass[ok] @ y.moments(trial) / p[ok, None]
    g.require(abs(float(p.sum()) - 1) < 1e-12, "mass")
    torch.testing.assert_close(truth, y.posterior(freq[ok], trial), atol=1e-12, rtol=0)
    return freq[ok], p[ok], truth


def tensor(x):
    return torch.tensor(x, dtype=g.DT)


def unpack(fit):
    return {
        "base": {k: tensor(v) for k, v in fit["base"].items()},
        "models": {
            k: {
                "theta": tensor(v["theta"]),
                "gates": {
                    kind: {
                        name: item if name == "interval" else tensor(item)
                        for name, item in opts.items()
                    }
                    for kind, opts in v["gates"].items()
                },
            }
            for k, v in fit["models"].items()
        },
    }


def residual(net, z, theta, key):
    if key == "nonlinear":
        x, cal = b.k.features(z)
        out = az.s.direct(torch.cat((x, cal), 1), theta)
        route = az.s.redirect(out, cal, theta, key)
        h = torch.cat((out, route[:, None], torch.ones_like(route[:, None])), 1)
        return h @ theta[76:].view(10, 4) / 4
    return az.contrasts(*b.inputs(net, z), theta, key).flatten(1) / 4


def gate(z, ref, sign, opts, kind):
    adjusted = ref * sign.square()
    features = b.prior_features(z, adjusted, kind)
    return b.accept(features, opts["before"]), features


def limited(net, z, ref, sign, theta, key, alpha, use):
    ans = ref.clone()
    if use.any():
        ans[use] += alpha * residual(net, z[use], theta, key)
    return ans * sign


def candidates(net, freq, fit, kind):
    """No held-out distribution enters this function."""
    params = fit["base"]
    blank = torch.zeros(len(freq), dtype=torch.bool)
    full = ~blank

    def cheap(v):
        return v, blank, blank

    methods = {
        "six": cheap(y.apply(freq / 8, params["six"])),
        "four": cheap(y.apply(y.empirical(freq), params["four"])),
        "plain.six": cheap(y.apply(freq / 8, params["plain"])),
    }
    error = 0.0
    for arm in (*b.ARMS, *CONTROLS):
        symmetric, key = b.unpack(arm)
        model = fit["models"]["matrix" if arm in CONTROLS else arm]
        z, sign, ref = b.canonical(freq, params, symmetric)
        theta = model["theta"]
        opts = model["gates"][kind]
        use, features = gate(z, ref, sign, opts, kind)
        before = limited(net, z, ref, sign, theta, key, 1, use)
        methods["before." + arm] = (before, use, use)
        if arm in CONTROLS:
            if arm in ("literal", "exact"):
                error = max(error, float((before - methods[PRIMARY][0]).abs().max()))
            continue
        delta = residual(net, z, theta, key)
        masked = ref + delta * use[:, None]
        torch.testing.assert_close(before, masked * sign, atol=1e-9, rtol=0)
        g.require(
            same(c.policy(before, kind), c.policy(masked * sign, kind)),
            "selective mismatch",
        )
        methods["always." + arm] = ((ref + delta) * sign, full, full)
        post = b.after_features(
            features, ref * sign.square(), (ref + delta) * sign.square(), kind
        )
        keep = b.accept(post, opts["after"])
        methods["after." + arm] = ((ref + delta * keep[:, None]) * sign, full, keep)
        weight = opts["interval"]["alpha"]
        active = l.include(
            l.margin(ref * sign.square(), kind), weight, opts["interval"]["limit"]
        )
        value = limited(net, z, ref, sign, theta, key, weight, active)
        all_then_mask = (ref + weight * delta * active[:, None]) * sign
        torch.testing.assert_close(value, all_then_mask, atol=1e-9, rtol=0)
        g.require(
            same(c.policy(value, kind), c.policy(all_then_mask, kind)),
            "interval mismatch",
        )
        methods["interval." + arm] = (value, active, active)
    g.require(error < 1e-9, "literal or direct projection")
    return methods, error


def decide(net, freq, fit, kind, env):
    # Policy controls with known laws are constructed separately from the learned paths.
    if kind == "Z":
        v = freq.new_zeros(len(freq), 4)
        v[:, 1] = 1
        methods = {"common": (v, None, None)}
        error = 0.0
    else:
        methods, error = candidates(net, freq, fit, kind)
    controls = {
        "omitted": y.posterior(freq, b.sources(env)),
        "full": y.posterior(freq),
        "known": y.posterior(freq, y.GRID[3 * env : 3 * env + 3]),
        "prior": y.moments(b.sources(env)).mean(0).expand(len(freq), 4),
    }
    for name, m in controls.items():
        methods[name] = (m, None, None)
    plans = {name: c.policy(data[0], kind) for name, data in methods.items()}
    if kind != "Z":
        for other in ("before.exact", "before.literal"):
            g.require(same(plans[PRIMARY], plans[other]), "projection policy")
    return plans, methods, error


def report(model, items):
    env = model["env"]
    net = g.network(model["seed"])
    fit = unpack(model)
    freq, p, truth = distribution(env, items)
    result = {}
    error = 0.0
    for kind in c.KINDS:
        plans, methods, diff = decide(net, freq, fit, kind, env)
        error = max(error, diff)
        values = c.scores(truth, kind)
        bound = c.expected(plans["known"], values)
        base = c.expected(plans["six" if kind != "Z" else "common"], values)
        rows = {}
        for name, plan in plans.items():
            _, use, keep = methods[name]
            ev = c.expected(plan, values)
            loss = bound[:, -1] - ev[:, -1]
            g.require(float(loss.min()) >= -2e-12, "conditional optimum")
            delta = ev[:, -1] - base[:, -1]
            rows[name] = {
                "expected": (p @ ev).tolist(),
                "loss": float(p @ loss),
                "better": float(p[delta > 1e-12].sum()),
                "worse": float(p[delta < -1e-12].sum()),
                "read": 0 if use is None else float(p[use].sum()),
                "keep": 0 if keep is None else float(p[keep].sum()),
            }
        result[kind] = rows
    return {
        "env": env,
        "initial": model["initial"],
        "support": len(freq),
        "max_error": error,
        "scores": result,
    }


@torch.inference_mode()
def study(path):
    with open(path) as fp:
        models = json.load(fp)
    items = histories()
    return {
        "seeds": {k: report(v, items) for k, v in models.items()},
        "fields": ["H", "J", "checks", "net"],
        "primary": PRIMARY,
        "bins": len(items[0]),
    }


if __name__ == "__main__":
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    print(json.dumps(study(sys.argv[1]), sort_keys=True, allow_nan=False))
