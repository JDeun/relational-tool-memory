"""WEDGEBILL. Price inspections for the final decision, then repair cached states."""

import json
import math

import rtm_repair_memodaydory_shrikebill as q
import torch
from rtm_repair_memodaydory_shrikebill import b, s
from torch.nn import functional as F

SEEDS = range(23101001, 23101009)


def components(x, axis, alpha):
    left, right = (x @ axis).unbind(-1)
    a, beta = 1.25 * (1 + alpha), 1.25 * (1 - alpha)
    c = a * (left + right)
    d = beta * (right - left)
    u, v = math.exp(-a * a), math.exp(-beta * beta)
    z = u * c.cosh() + v * d.cosh()
    return u * c.sinh() / z, v * d.sinh() / z


def branches(p):
    w = b.initial(p)
    response = (
        1 + p.now * b.Z.T[:, None, None, :] * torch.tensor([-1, 1])[None, :, None, None]
    ) / 2
    one = w[:, None, None] * response
    two = one[:, :, :, None, None] * response

    def compact(a):
        mass = a.sum(-1)
        return mass.sum(-1), mass[..., 0] - mass[..., 1]

    return tuple(compact(a) for a in (w, one, two))


def choose(skip, values, mass):
    best = skip
    action = torch.full_like(skip, -1, dtype=torch.long)
    for j in range(3):
        v = values[..., j] - b.PRICE * mass
        improve = v > best + b.TOL * mass
        action = torch.where(improve, j, action)
        best = torch.where(improve, v, best)
    return best, action


def plan(table, index, components, prune):
    a, d = (z.flatten() for z in components)
    rho = table[0][1][index]
    fixed = a.abs() >= d.abs()
    oracle = ((1 + rho) * (a + d).abs() + (1 - rho) * (a - d).abs()) / 2
    cheap = (oracle - (a + d * rho).abs()) / 2 <= b.PRICE
    rows = torch.where(~(fixed | cheap))[0] if prune else torch.arange(len(a))
    idx = index[rows]

    def pay(level):
        mass, delta = (z[idx] for z in table[level])
        shape = (-1,) + (1,) * (mass.ndim - 1)
        return mass, (
            mass + (a[rows].view(shape) * mass + d[rows].view(shape) * delta).abs()
        ) / 2

    m0, v0 = pay(0)
    m1, v1 = pay(1)
    _, v2 = pay(2)
    best, second = choose(v1, v2.sum(-1), m1)
    _, first = choose(v0, best.sum(-1), m0)
    actions = torch.full((len(a), 3), -1, dtype=torch.long)
    actions[rows, 0] = first
    actions[rows, 1:] = torch.where(
        first[:, None] >= 0, second[torch.arange(len(rows)), first.clamp_min(0)], -1
    )
    return actions, {
        "invariant": int(fixed.sum()),
        "too_costly": int((cheap & ~fixed).sum()),
        "planned": len(rows),
    }


def collect(obs, ask, actions):
    a = actions[:, 0]
    y = ask(a, torch.zeros_like(a))
    j = actions[torch.arange(len(a)), 1 + (y.prod(1) > 0).long()]
    z = ask(j, (j == a).long())
    return b.Log(obs, torch.stack((a, j), 1), torch.stack((y, z), 1))


def trial(seed, n, axis, law):
    obs, ask, truth = b.world(seed, 2 * n, law)
    x, bits = q.inputs(seed + 20000, n, axis, 0.6)
    return obs, ask, x, q.targets(bits, truth.r.reshape(n, 2))


def acquire(obs, ask, x, est, table):
    comp = components(x, *est)
    idx = b.index(obs)
    a, counts = plan(table, idx, comp, True)
    exact, _ = plan(table, idx, comp, False)
    assert torch.equal(a, exact)
    return collect(obs, ask, a), comp, counts


def policy_score(log, p, comp, x, y, est):
    mean, features = q.evidence(log, p)
    data = q.Batch(x, mean, features, y)
    prob = (1 + comp[0] + comp[1] * mean) / 2
    exact = q.direct(x, mean, *est)
    error = float((exact - prob).abs().max())
    assert error < 1e-9 and torch.equal(prob > 0.5, exact > 0.5)
    correct = (prob > 0.5) == y.bool()
    checks = (log.actions >= 0).sum(-1).reshape_as(y)
    net = correct.double() - b.PRICE * checks
    info = {
        "hits": int(correct.sum()),
        "pairs": int(correct.all(1).sum()),
        "checks": int(checks.sum()),
        "net": float(net.sum()),
        "max_error": error,
    }
    return info, net.sum(-1), prob, data


def compare(obs, ask, x, y, est, table, p, tree):
    log, comp, counts = acquire(obs, ask, x, est, table)
    row, net, prob, d = policy_score(log, p, comp, x, y, est)
    results = {"task": row}
    other = {
        "relation": b.collect(obs, ask, tree),
        "none": collect(obs, ask, torch.full((len(x) * 2, 3), -1, dtype=torch.long)),
    }
    for k, rec in other.items():
        ctrl, m, pr, _ = policy_score(rec, p, comp, x, y, est)
        results[k] = {**ctrl, "best": float((net - m).max()), **s.contrast(pr, prob, y)}
    return log, d, prob, {**results, "counts": counts}


class Cache:
    """Dense backing store. Validity mask tracks actual encoder work."""

    def __init__(self, net, x):
        self.net = net
        self.x = x.reshape(-1, 2, 8)
        self.h = x.new_zeros(len(self.x), 2, 16)
        self.present = torch.zeros(len(self.x), 2, dtype=torch.bool)
        self.decision = torch.zeros(len(self.x), dtype=torch.bool)
        self.calls = 0

    def fetch(self, i, j):
        missing = ~self.present[i, j]
        rows = i[missing]
        ids = j[missing]
        if len(rows):
            self.h[rows, ids] = self.net.stem(self.x[rows, ids])
            self.present[rows, ids] = True
            self.calls += len(rows)
        return self.h[i, j]

    def update(self, i, r):
        if not len(i):
            return
        t = r.flatten()[i]
        first = (t >= 0).long()
        primary = self.fetch(i, first)
        head = self.net.head
        z = head[0](primary)
        d = F.linear(self.net.vector(t), head[0].weight).abs()
        weight = head[2].weight
        lower, upper = (z - d).tanh(), (z + d).tanh()
        low = head[2](torch.where(weight >= 0, lower, upper)).sigmoid().flatten()
        high = head[2](torch.where(weight >= 0, upper, lower)).sigmoid().flatten()
        w = (1 + t.abs()) / 2
        yes = w * low > 0.5 + 1e-10
        maybe = ~(yes | (w * high + 1 - w < 0.5 - 1e-10))
        self.decision[i] = yes
        j = i[maybe]
        if len(j):
            h = self.fetch(j, 1 - first[maybe])
            pair = torch.stack((primary[maybe], h), 1)
            g = (pair @ self.net.k).tanh().flip(-1)[..., None]
            v = self.net.vector(t[maybe])
            out = head(pair + v[:, None, :] * g).sigmoid()
            self.decision[j] = s.combine(out, -t[maybe].abs()).flatten() > 0.5


def repair(net, d, log, p):
    rec = q.change(log)
    damaged = d._replace(mean=q.evidence(rec, p)[0])
    old = net.route(damaged)
    new = net.route(d)
    cache = Cache(net, d.x)

    def verify(route):
        full = net.read(d.x, route)[0] > 0.5
        assert torch.equal(cache.decision, full.flatten())
        return full

    cache.update(torch.arange(old.numel()), old)
    before = verify(old)
    n0 = cache.calls
    idx = torch.where((log.actions[:, 0] >= 0) & (torch.arange(old.numel()) % 2 == 0))[
        0
    ]
    cache.update(idx, new)
    clean = verify(new)
    n1 = cache.calls
    for route in (old, new):
        cache.update(idx, route)
        verify(route)
    assert cache.calls == n1 == int(cache.present.sum())
    assert torch.equal(before[:, 1], clean[:, 1])
    return {
        "initial": n0,
        "affected": len(idx),
        "extra": n1 - n0,
        "valid": n1,
        "capacity": cache.present.numel(),
        "changed": int((before != clean).sum()),
        **s.contrast(before, clean, d.y),
    }


def wiring(seed):
    offset = seed + 500000
    torch.manual_seed(offset)
    axis = s.unit(offset)
    start = q.Reader().double()
    p = b.fit(b.world(offset + 1000, 4096, b.Law(), True))
    table = branches(p)
    tree = b.tree(p)
    base = q.plain(offset + 2000, 64 * 128, axis)
    obs, ask, x, y = trial(offset + 3000, 96 * 128, axis, b.Law())
    # Only the unlabeled projections enter the covariance estimator.
    u = s.combine(base.x, base.mean)
    u = (u * (2 * base.y - 1)[..., None]).mean((0, 1))
    u = u / u.norm()
    a, c = (x @ u).reshape(-1, 2).unbind(-1)
    alpha = float(((a - a.mean()) * (c - c.mean())).mean() / (2 * 1.25**2))
    est = u, alpha
    rec, _, _ = acquire(obs, ask, x, est, table)
    relation = q.Batch(x, *q.evidence(rec, p), y)
    models = {
        k: q.train(start, base, relation, k)[0] for k in ("adapter", "native", "late")
    }
    rows = {}
    with torch.no_grad():
        ordinary = q.plain(offset + 4000, 1024, axis)
        pred = {
            k: m.read(ordinary.x, ordinary.mean, "late")[0] for k, m in models.items()
        }
        rows["plain"] = s.grade(pred, {}, ordinary.y, 0.0)
        for j, (name, law) in enumerate(b.LAWS.items()):
            args = trial(offset + 40000 + 1000 * j, 1024, axis, law)
            log, d, prob, metrics = compare(*args, est, table, p, tree)
            scores, _, err = q.trace(models, d, log, p)
            scores["direct"] = prob
            rows[name] = {
                **s.grade(scores, {}, d.y, err),
                "policy": metrics,
                "cache": repair(models["native"], d, log, p),
            }
    return {
        "seed": seed,
        "fit": p._asdict(),
        "alpha": alpha,
        "train_checks": int((rec.actions >= 0).sum()),
        "rows": rows,
    }


def summarize(rows):
    z = s.summary(rows)
    groups = [r["policy"] for r in rows]
    policy = b.total(groups)
    for name in ("none", "relation"):
        delta = [a["task"]["net"] - a[name]["net"] for a in groups]
        k = policy[name]
        k["delta"] = sum(delta)
        k["leave_wire"] = sum(delta) - max(delta)
        k["best"] = max(a[name]["best"] for a in groups)
        k["leave_pair"] = sum(delta) - k["best"]
        k["wins"] = sum(d > 0 for d in delta)
    ok = all(
        policy[k][v] > 0
        for k in ("none", "relation")
        for v in ("leave_wire", "leave_pair")
    )
    policy["passed"] = ok and policy["task"]["checks"] < policy["relation"]["checks"]
    return {**z, "policy": policy, "cache": b.total([r["cache"] for r in rows])}


def study(seeds=SEEDS):
    wires = [wiring(i) for i in seeds]
    rows = {k: summarize([r["rows"][k] for r in wires]) for k in b.LAWS}
    plain = s.summary([r["rows"]["plain"] for r in wires])
    keep = (
        plain["arms"]["adapter"]["correct"] - plain["arms"]["native"]["correct"]
        <= 0.005 * plain["n"]
    )
    wins = {
        k: all(s.robust(row, k) for row in rows.values())
        for k in rows["usual"]["arms"]
        if k != "native"
    }
    return {
        "test": rows,
        "plain": plain,
        "wires": wires,
        "preserved": keep,
        "beats": wins,
        "candidate": keep and all(wins.values()),
        "policy": rows["usual"]["policy"]["passed"],
        "restored": True,
    }


if __name__ == "__main__":
    print(json.dumps(study(), sort_keys=True, separators=(",", ":")))
