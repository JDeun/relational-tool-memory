"""MARSHWREN. Fit the intervened residual stream on independently oriented controls."""

import json

import rtm_repair_memodaydory_nightparrot as n
import torch
from rtm_repair_memodaydory_nightparrot import D, a, b, c, l, train

SEEDS = range(38101001, 38101013)
SIZE = 448


def scale(x):
    return torch.stack(
        (torch.ones_like(x), torch.where(x < 0, -1.0, 1.0).to(x.dtype)), 1
    ).unsqueeze(-1)


def residual(net, z, step, s, gates):
    h = (z + gates[0] * step) * s
    return h + gates[1] * (net.layer(h, 1) - h)


def objective(data, labels, p):
    return -((1 + labels * train.score(data, p)) / 2).log().mean()


def fit_joint(net, z, y, s, full):
    gates = torch.ones(2, dtype=D, requires_grad=True)
    step = net.layer(z, 0) - z
    init = residual(net, z, step, s, gates.detach())
    p = train.initial(init, y, full).detach().clone().requires_grad_()
    opt = torch.optim.Adam([gates, p], lr=0.05, foreach=False)
    for _ in range(80):
        opt.zero_grad()
        loss = objective(residual(net, z, step, s, gates), y, p)
        loss.backward()
        opt.step()
        with torch.no_grad():
            gates.clamp_(0, 1)
    return gates.detach(), p.detach()


def fit(net, z, labels, rng):
    direction = c.sign((len(z),), rng)
    s = scale(direction)
    y = direction * labels
    modes = {
        "raw": (z, labels),
        "output": (n.features(net, z), labels),
        "fixed": (net.layer(net.layer(z, 0) * s, 1), y),
    }
    choices = {}
    for key, (x, t) in modes.items():
        choices[key] = []
        for full in (False, True):
            _, v = train.train(x[:SIZE], t[:SIZE], full)
            loss = float(objective(x[SIZE:], t[SIZE:], v))
            choices[key].append((loss, v))
    choices["joint"] = []
    u = z[SIZE:]
    step = net.layer(u, 0) - u
    for full in (False, True):
        gates, v = fit_joint(net, z[:SIZE], y[:SIZE], s[:SIZE], full)
        valid = residual(net, u, step, s[SIZE:], gates)
        choices["joint"].append((float(objective(valid, y[SIZE:], v)), v, gates))
    ix = {k: int(items[1][0] < items[0][0]) for k, items in choices.items()}
    selected = {k: v[ix[k]][1] for k, v in choices.items()}
    selected["tiny"] = choices["raw"][0][1]
    selected["matrix"] = choices["raw"][1][1]
    return choices["joint"][ix["joint"]][2], selected, ix


def score(net, z, k, mu, weights, gates, skip=True):
    ids = n.bounds(k, mu) if skip else torch.ones_like(k, dtype=torch.bool)
    h = z[ids]
    x = residual(net, h, net.layer(h, 0) - h, scale(mu[ids]), gates)
    out = k.clone()
    out[ids] += mu[ids].abs() * train.score(x, weights)
    return ids, x, out


def explicit(net, z, k, mu, weights, gates):
    ids = n.bounds(k, mu)
    x = z[ids]
    sign = scale(mu[ids])
    hidden = x + gates[0] * (net.layer(x, 0) - x)
    key = "model.layers.1."
    u = net.norm(hidden) * net.w[key + "norm.weight"]
    up = net.linear(key + "mixer.up_proj", u)
    dl = net.linear(key + "mixer.down_proj", (up * sign).relu().square())
    a = hidden[:, 0] + gates[1] * dl[:, 0]
    b = hidden[:, 1] * sign[:, 1] + gates[1] * dl[:, 1]
    val = (
        (a @ weights[0]) * (b @ weights[1])
        if len(weights) == 2
        else ((a @ weights) * b).sum(1)
    )
    out = k.clone()
    out[ids] += 0.75 * mu[ids].abs() * val.tanh()
    return out


def trial(net, rng, mode, policy):
    g, h, y, zp = n.world(rng)
    audit = n.collect(policy, y, zp)
    cycle = torch.zeros_like(audit)
    cycle[:, 3::4] = zp[:, 3::4]
    mu = n.posterior(h, y, audit)
    z0, labels, z, k, target = n.issue(rng, mode, g)
    gates, heads, choice = fit(net, z0, labels, rng)

    def apply(m):
        return score(net, z, k, m, heads["joint"], gates)

    edit = torch.ones_like(h)
    edit[:, 2] = -1
    noisy = n.posterior(h * edit, y * edit, audit * edit)
    bad = apply(noisy)
    good = apply(mu)
    for v, reference in ((noisy, bad), (mu, good)):
        assert all(
            torch.equal(one, two) for one, two in zip(apply(v), reference, strict=True)
        )
    ids, _, pred = good
    full = score(net, z, k, mu, heads["joint"], gates, False)[2]
    assert torch.equal(full > 0, pred > 0)
    out = {
        key: apply(value)[2]
        for key, value in (
            ("off", n.posterior(h, y, audit, False)),
            ("inverse", -mu),
            ("periodic", n.posterior(h, y, cycle)),
            ("current", (0.5 * h * y).flatten().repeat_interleave(2)),
        )
    }
    out["fixed"] = n.route(net, z, heads["fixed"], k, mu)[2]
    for name in ("tiny", "matrix", "raw", "output"):
        value = k.clone()
        x = n.features(net, z[ids]) if name == "output" else z[ids]
        value[ids] += mu[ids] * train.score(x, heads[name])
        out[name] = value
    out["common"] = k
    out["direct"] = explicit(net, z, k, mu, heads["joint"], gates)
    error = float((out["direct"] - pred).abs().max())
    assert error < 1e-11
    return {
        "counts": n.compare(pred, out, g, target),
        "skip": int((~ids).sum()),
        "gates": gates.tolist(),
        "choice": choice,
        "changed": int(((bad[2] > 0) != (pred > 0)).sum()),
        "error": error,
    }


def wire(seed, policy):
    cfg, w, _ = a.fixture(seed, rows=1, length=2)
    net = a.Dory(cfg, w, a.recurrent)
    rng = torch.Generator().manual_seed(seed + 100)
    x = torch.randn(48, 2, 8, generator=rng, dtype=D)
    base = a.path(net, x)[-1]
    test = {m: trial(net, rng, m, policy) for m in n.MODES}
    assert torch.equal(a.path(net, x)[-1], base)
    return {"seed": seed, "test": test}


def study(seeds=SEEDS):
    policy = b.Stop((16, 8)).policy
    wires = [wire(seed, policy) for seed in seeds]
    test = {}
    for m in n.MODES:
        rows = [w["test"][m] for w in wires]
        metrics = n.pool(rows)
        wins = {k: all(l.wins(t, k) for t in metrics.values()) for k in metrics["all"]}
        chosen = {
            k: sum(row["choice"][k] == int(m == "distributed") for row in rows)
            for k in rows[0]["choice"]
        }
        gates = [sum(v["gates"][j] for v in rows) / len(rows) for j in range(2)]
        test[m] = {
            "metrics": metrics,
            "wins": wins,
            "chosen": chosen,
            "gates": gates,
            "error": max(row["error"] for row in rows),
            "skip": sum(row["skip"] for row in rows),
            "changed": sum(row["changed"] for row in rows),
        }
    return {
        "wires": wires,
        "test": test,
        "found": all(t["chosen"]["joint"] >= 10 for t in test.values()),
        "better": all(t["wins"]["fixed"] and t["wins"]["raw"] for t in test.values()),
        "candidate": all(all(t["wins"].values()) for t in test.values()),
    }


if __name__ == "__main__":
    print(json.dumps(study(), sort_keys=True, allow_nan=False))
