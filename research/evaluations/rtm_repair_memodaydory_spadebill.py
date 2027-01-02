"""SPADEBILL. Learn a changing calibration channel without seeing target labels."""

import json
from itertools import permutations, product
from typing import NamedTuple

import torch

D = torch.float64
SEEDS = range(22101001, 22101013)
Z = torch.tensor(list(permutations((1, -1, 0))), dtype=D)
R = torch.tensor([1.0, -1.0], dtype=D)
PRICE = 1 / 64
TOL = 1e-12
SIGNS = torch.tensor(list(product((-1.0, 1.0), repeat=6)), dtype=D)
BITS = 2 ** torch.arange(5, -1, -1)


class Law(NamedTuple):
    redraw: float = 0.25
    error: float = 0.125
    broken: float = 0.0


LAWS = {
    "usual": Law(),
    "kept": Law(0.0),
    "reset": Law(1.0),
    "noise": Law(error=0.25),
    "split": Law(broken=0.5),
}


class Params(NamedTuple):
    past: float
    now: float
    redraw: float


class Observed(NamedTuple):
    old: torch.Tensor
    current: torch.Tensor


class Truth(NamedTuple):
    r: torch.Tensor
    z: torch.Tensor
    old: torch.Tensor
    redrawn: torch.Tensor


class Tree(NamedTuple):
    first: torch.Tensor
    second: torch.Tensor
    value: torch.Tensor


class Log(NamedTuple):
    data: Observed
    actions: torch.Tensor
    responses: torch.Tensor


def parameters(law):
    a = (1 - 2 * law.error) ** 2
    return Params(a, a * (1 - law.broken), law.redraw)


def uniform(rng, shape):
    return torch.rand(shape, generator=rng, dtype=D)


def reports(z, r, error, broken, noise):
    # The hidden execution, two report errors and a possible unrelated execution
    # are independent. A zero assignment is always disconnected.
    h, a, b, m, u = noise.unbind(-1)

    def sign(q, p=0.5):
        return 1 - 2 * (q < p).double()

    latent = sign(h)
    marker = latent * r * sign(a, error)
    witness = torch.where((z == 0) | (m < broken), sign(u), latent * z) * sign(b, error)
    return torch.stack((marker, witness), -1)


class Device:
    def __init__(self, z, law, rng, budget=2):
        self._z = z
        self._law = law
        self._noise = uniform(rng, (len(z), 3, budget, 5))

    def __call__(self, kind, visit):
        assert kind.shape == visit.shape == (len(self._z),)
        out = self._z.new_zeros(len(kind), 2)
        rows = torch.where(kind >= 0)[0]
        j = kind[rows]
        out[rows] = reports(
            self._z[rows, j],
            1,
            self._law.error,
            self._law.broken,
            self._noise[rows, j, visit[rows]],
        )
        return out


def world(seed, n, law, calibration=False, budget=2):
    rng = torch.Generator().manual_seed(seed)
    old = torch.randint(6, (n,), generator=rng)
    changed = uniform(rng, (n,)) < law.redraw
    z = torch.where(changed, torch.randint(6, (n,), generator=rng), old)
    r = (
        torch.ones(n, dtype=D)
        if calibration
        else 1 - 2 * (uniform(rng, (n,)) < 0.5).double()
    )
    past = reports(Z[old], 1, law.error, 0, uniform(rng, (n, 3, 5)))
    current = reports(Z[z], r[:, None], law.error, law.broken, uniform(rng, (n, 3, 5)))
    obs = Observed(past, current)
    if calibration:
        return obs
    return obs, Device(Z[z], law, rng, budget), Truth(r, z, old, changed)


def fit(calibration):
    old, now = (a.prod(-1) for a in calibration)
    pooled = torch.cat((old, now))
    rho2 = float((-3 * (pooled * pooled.roll(1, 1)).mean()).clamp(0.01, 0.99))
    redraw = float((1 - 1.5 * (old * now).mean() / rho2).clamp(0, 1))
    return Params(rho2**0.5, rho2**0.5, redraw)


def index(data):
    return (torch.cat([x.prod(-1) for x in data], 1) > 0).long() @ BITS


def norm(w):
    return w / w.sum((1, 2), keepdim=True)


def initial(p):
    # Old calibration is marginalized analytically. Shape history x sign x assignment.
    prior = (1 + p.past * SIGNS[:, :3, None] * Z.T).prod(1)
    prior = prior / prior.sum(-1, keepdim=True)
    start = (1 - p.redraw) * prior + p.redraw / 6
    like = (1 + p.now * SIGNS[:, None, 3:, None] * R[None, :, None, None] * Z.T).prod(2)
    return norm(start[:, None, :] * like)


def branch(w, p, j, b):
    return w * ((1 + p.now * b * Z[:, j]) / 2)


def best(w, p, left, price):
    value = w.sum(2).amax(1)
    choice = torch.full((len(w),), -1, dtype=torch.long)
    if left:
        for j in range(3):
            action = sum(
                best(branch(w, p, j, b), p, left - 1, price)[0] for b in (-1, 1)
            ) - price * w.sum((1, 2))
            imp = action > value + TOL * w.sum((1, 2))
            choice[imp] = j
            value = torch.where(imp, action, value)
    return value, choice


def tree(p, price=PRICE):
    w = initial(p)
    value, first = best(w, p, 2, price)
    children = []
    for b in (-1, 1):
        sub = norm(w * (1 + p.now * b * Z.T[first.clamp_min(0), None, :]))
        second = best(sub, p, 1, price)[1]
        children.append(torch.where(first >= 0, second, -1))
    return Tree(first, torch.stack(children, 1), value)


def collect(data, ask, policy):
    idx = index(data)
    a = policy.first[idx]
    y = ask(a, torch.zeros_like(a))
    b = policy.second[idx, (y.prod(1) > 0).long()]
    assert not ((a < 0) & (b >= 0)).any()
    z = ask(b, (a == b).long())
    return Log(data, torch.stack((a, b), 1), torch.stack((y, z), 1))


def posterior(log, p):
    w = initial(p)[index(log.data)]
    for a, x in zip(log.actions.T, log.responses.prod(-1).T, strict=True):
        w = w * (1 + p.now * x[:, None, None] * Z.T[a.clamp_min(0), None, :])
    return norm(w)


def direct(log, p):
    # Independent sum over old permutations followed by separate sign likelihoods.
    x, y = (v.prod(-1) for v in log.data)
    old = (1 + p.past * x[:, None, :] * Z).prod(2)
    transition = (1 - p.redraw) * torch.eye(6, dtype=D) + p.redraw / 6
    prior = old @ transition
    probes = log.responses.prod(-1)
    coeff = Z.T[log.actions.clamp_min(0)]
    checked = (1 + p.now * probes[:, :, None] * coeff).prod(1)
    return norm(
        torch.stack(
            [
                prior * checked * (1 + p.now * r * y[:, None, :] * Z).prod(-1)
                for r in (1, -1)
            ],
            1,
        )
    )


def damage(log):
    x = log.responses.clone()
    x[:, 0, 1] *= -1
    return log._replace(responses=x)


def sign(w):
    return w[:, 0].sum(1) >= 0.5 - TOL


def grade(w, log, t):
    pred = sign(w)
    ok = pred == (t.r > 0)
    ntests = (log.actions >= 0).sum(1)
    score = ok.double() - PRICE * ntests
    mass = w.sum(1)
    z = (mass >= mass.amax(1, keepdim=True) - TOL).long().argmax(1)

    def group(mask):
        return {
            "n": int(mask.sum()),
            "hits": int(ok[mask].sum()),
            "checks": int(ntests[mask].sum()),
            "net": float(score[mask].sum()),
        }

    return {
        **group(torch.ones_like(ok)),
        "brier": float((w[:, 0].sum(1) - (t.r > 0).double()).square().sum()),
        "order": int((z == t.z).sum()),
        "inverse": int(((Z[z] == -1) & (Z[t.z] == -1)).any(1).sum()),
        "irrelevant": int(((Z[z] == 0) & (Z[t.z] == 0)).any(1).sum()),
        "renewed": group(t.redrawn),
        "changed": group(t.z != t.old),
        "twice": int((ntests == 2).sum()),
        "skip": int((ntests == 0).sum()),
    }


def total(rows):
    return {
        k: total([r[k] for r in rows])
        if isinstance(v, dict)
        else (max(r[k] for r in rows) if k == "max_error" else sum(r[k] for r in rows))
        for k, v in rows[0].items()
    }


def evaluate(obs, ask, t, p, law):
    base = tree(p)
    fixed = Tree(torch.zeros_like(base.first), torch.ones_like(base.second), base.value)
    skip = Tree(
        torch.full_like(base.first, -1), torch.full_like(base.second, -1), base.value
    )
    trust, ignore = p._replace(redraw=0.0), p._replace(redraw=1.0)
    known = parameters(law)
    trials = {
        "learned": (p, base),
        "trust": (trust, tree(trust)),
        "ignore": (ignore, tree(ignore)),
        "fixed": (p, fixed),
        "skip": (p, skip),
        "known": (known, tree(known)),
    }
    rows = {}
    for name, (params, policy) in trials.items():
        log = collect(obs, ask, policy)
        w = posterior(log, params)
        reference = direct(log, params)
        error = (w - reference).abs().max().item()
        assert error < 1e-10 and torch.equal(sign(w), sign(reference))
        rows[name] = {**grade(w, log, t), "max_error": error}
        if name == "learned":
            wrong = damage(log)
            bad = posterior(wrong, p)
            clean = damage(wrong)
            undo = damage(clean)
            assert torch.equal(log.responses, clean.responses) and torch.equal(
                wrong.responses, undo.responses
            )
            assert torch.equal(w, posterior(clean, p)) and torch.equal(
                bad, posterior(undo, p)
            )
            assert torch.equal(w, posterior(damage(undo), p))
            old = sign(bad) == (t.r > 0)
            new = sign(w) == (t.r > 0)
            rows[name].update(
                {"fixed": int((new & ~old).sum()), "lost": int((old & ~new).sum())}
            )
    return rows


def study():
    wires = []
    for seed in SEEDS:
        p = fit(world(seed + 1000, 4096, Law(), True))
        rows = {}
        for j, (name, law) in enumerate(LAWS.items()):
            rows[name] = evaluate(*world(seed + 10000 + 1000 * j, 4096, law), p, law)
        wires.append({"seed": seed, "fit": p._asdict(), "rows": rows})
    aggregate = total([w["rows"] for w in wires])
    for k, stats in aggregate.items():

        def margins(rows, key):
            gains = [r["learned"]["net"] - r[key]["net"] for r in rows]
            return {
                "delta": sum(gains),
                "min_leave": sum(gains) - max(gains),
                "wins": sum(a > 0 for a in gains),
            }

        stats["comparisons"] = {
            key: margins([w["rows"][k] for w in wires], key)
            for key in stats
            if key != "learned"
        }
        stats["passed"] = all(
            stats["comparisons"][key]["min_leave"] > 0 for key in ("skip", "fixed")
        )
    return {
        "seeds": list(SEEDS),
        "wires": wires,
        "summary": aggregate,
        "restored": True,
    }


if __name__ == "__main__":
    print(json.dumps(study(), sort_keys=True, separators=(",", ":")))
