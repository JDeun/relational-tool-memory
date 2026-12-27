"""REEDLING. Merge posteriors, choose one instrument, and learn to interpret it."""

import json
from typing import NamedTuple

import rtm_repair_memodaydory_monkbird as m
import torch
from rtm_repair_memodaydory_monkbird import l, n
from torch import nn
from torch.nn import functional as F

SEEDS = range(34501001, 34501009)
CASES = {
    "base": (0.625, 0.25),
    "weak": (0.375, 0.25),
    "faint": (0.1875, 0.25),
    "copy": (0.625, 0.75),
    "blind": (0.125, 0.0),
}
LINEAR = ("adapter", "finetune", "native")
INDEX = torch.arange(12)
KIND = (INDEX >= 4).long()
MASK = torch.cat(
    ((n.REL[:, None] // 2 == torch.arange(4)).double(), torch.eye(8, dtype=n.D)), 1
)


class World(NamedTuple):
    perm: torch.Tensor
    flags: torch.Tensor
    potential: torch.Tensor


def signs(shape, g):
    return torch.randint(2, shape, generator=g) * 2 - 1


def readings(b, eligible, kind, u, v, g):
    rate = 0.5 + eligible * (2.0 + kind) / 8
    f = b * torch.where(m.rand(b.shape, g) < rate, 1, -1)
    flags = signs(b.shape, g).double()
    x = f[..., None] * (u + 1.25 * flags[..., None] * v) + torch.randn(
        (*b.shape, 8), generator=g, dtype=n.D
    )
    return flags, x


def dataset(r, u, v, g):
    size = len(r) * 2
    perm = m.rand((size, 8), g).argsort(1)
    true_slot = (perm == r.repeat_interleave(2)[:, None]).long().argmax(1)
    targets = signs((size,), g)
    flags, x = readings(targets[:, None].expand(-1, 12), MASK[true_slot], KIND, u, v, g)
    return World(perm, flags, x), (targets > 0).view(-1, 2)


def model_score(key, model, init, x, flag, kind, plain=False):
    if key in LINEAR:
        u, v, theta = model
        score = (x @ u + flag * (x @ v)).tanh()
        return score if plain else score * theta.sigmoid()[kind]
    features = x if key == "generic" else (x @ init)[:, None]
    tag = kind.double() * 2 - 1 if not plain else torch.zeros_like(flag)
    return model(torch.cat((features, flag[:, None], tag[:, None]), 1)).flatten().tanh()


def train(u, v, g):
    a, y = n.general(4096, u, g)
    anchor = (a * (2 * y.double() - 1)[:, None]).mean(0)
    b = signs((4096,), g)
    kind = torch.randint(2, (4096,), generator=g)
    flag, x = readings(b, torch.ones_like(b, dtype=n.D), kind, u, v, g)

    def theta():
        return nn.Parameter(torch.zeros(2, dtype=n.D))

    def free(z):
        return nn.Parameter(z.clone())

    zero = torch.zeros_like(anchor)
    models = {
        "adapter": (anchor, free(zero), theta()),
        "finetune": (free(anchor), free(zero), theta()),
        "native": (*[free(r) for r in n.normal(2, g) / 8], theta()),
        "generic": n.net(10),
        "late": n.net(3),
    }
    batches = [
        (i, j)
        for _ in range(4)
        for i, j in zip(
            torch.randperm(len(y), generator=g).split(256),
            torch.randperm(len(x), generator=g).split(256),
            strict=True,
        )
    ]
    weights = {}

    def objective(z, target):
        return F.binary_cross_entropy(
            ((1 + z) / 2).clamp(1e-12, 1 - 1e-12), target.double()
        )

    for k, model in models.items():
        variables = (
            [r for r in model if r.requires_grad]
            if k in LINEAR
            else list(model.parameters())
        )
        opt = torch.optim.Adam(variables, lr=0.05, foreach=False)
        for i, j in batches:
            a0 = model_score(k, model, anchor, a[i], flag[i] * 0, kind[i], True)
            b0 = model_score(k, model, anchor, x[j], flag[j], kind[j])
            loss = (objective(a0, y[i]) + objective(b0, b[j] > 0)) / 2
            opt.zero_grad()
            loss.backward()
            opt.step()
        with torch.no_grad():
            if k in LINEAR:
                weights[k] = model[2].sigmoid().detach()
            else:
                valid = (model_score(k, model, anchor, x, flag, kind) > 0) == (b > 0)
                weights[k] = torch.stack(
                    [valid[kind == i].double().mean() * 2 - 1 for i in range(2)]
                ).clamp_min(0)
    return models, anchor, weights


def merge(w):
    z = w.view(-1, 4, 2)
    return z.sum(2), z[:, :, 0] - z[:, :, 1]


def scores(mass, diff, rates):
    small = torch.stack((mass + diff, mass - diff), 2).flatten(1) / 2
    return torch.cat((mass * rates[0], small * rates[1]), 1)


def arg(z):
    return (z >= z.amax(1, keepdim=True) - 1e-12).long().argmax(1)


def route(perm, belief):
    return belief.repeat_interleave(2, 0).gather(1, perm)


def fetch(world, action):
    i = torch.arange(len(action))
    return world.potential[i, action], world.flags[i, action], KIND[action]


def read(world, act, key, model, anchor):
    x, g, k = fetch(world, act)
    return model_score(key, model, anchor, x, g, k)


def run(world, belief, key, model, anchor, rates):
    w = route(world.perm, belief)
    a, b = merge(w)
    z = scores(a, b, rates)
    act = arg(z)
    pred = read(world, act, key, model, anchor)
    return w, a, b, z, act, pred


def direct(world, belief, model, rates):
    weights = belief.repeat_interleave(2, 0)
    membership = MASK[world.perm.argsort(1)]
    z = (membership * weights[:, :, None]).sum(1) * rates[KIND]
    action = arg(z)
    x, g, k = fetch(world, action)
    u, v, theta = model
    val = (x * (u + g[:, None] * v)).sum(1).tanh() * theta.sigmoid()[k]
    return z, action, val


def verify(world, clean, dirty, key, model, anchor, rates):
    run_clean = run(world, clean, key, model, anchor, rates)
    run_bad = run(world, dirty, key, model, anchor, rates)
    maxerr = 0.0
    for prior, reference in ((clean, run_clean), (dirty, run_bad), (clean, run_clean)):
        current = run(world, prior, key, model, anchor, rates)
        assert all(torch.equal(a, b) for a, b in zip(reference, current, strict=True))
        ext = direct(world, prior, model, rates)
        assert torch.equal(ext[1], current[4])
        assert torch.equal(ext[2] > 0, current[5] > 0)
        maxerr = max(
            maxerr,
            float((ext[2] - current[5]).abs().max()),
            float((ext[0] - current[3]).abs().max()),
        )
    assert maxerr < 1e-12
    return run_clean, run_bad, maxerr


def test_case(params, r, u, v, g, models, anchor, weights):
    z = m.history(r, *params, g)
    bad = z.clone()
    bad[:, 0] ^= 1
    clean = m.posterior(z, *params)
    dirty = m.posterior(bad, *params)
    world, y = dataset(r, u, v, g)
    branches = {
        name: verify(world, clean, dirty, name, models[name], anchor, weights[name])
        for name in LINEAR
    }
    values = {k: out[0][-1] for k, out in branches.items()}
    for k in ("generic", "late"):
        values[k] = run(world, clean, k, models[k], anchor, weights[k])[-1]
    result = {}
    for k, (state, wrong, err) in branches.items():
        w, _, _, gain, act, out = state
        model = models[k]
        x, flag, kind = fetch(world, act)

        def choose(action, k=k, model=model):
            return read(world, action, k, model, anchor)

        flat = torch.full_like(clean, 0.125)
        opp = clean[:, n.REL ^ 1]
        ref = direct(world, clean, model, weights[k])
        arms = {
            **values,
            "direct": ref[-1],
            "broad": choose(arg(gain[:, :4])),
            "focused": choose(arg(gain[:, 4:]) + 4),
            "mode": choose(arg(w) + 4),
            "no_memory": run(world, flat, k, model, anchor, weights[k])[-1],
            "wrong_memory": run(world, opp, k, model, anchor, weights[k])[-1],
            "no_side": model_score(k, model, anchor, x, flag * 0, kind),
            "wrong_side": model_score(k, model, anchor, x, -flag, kind),
            "corrupt": wrong[-1],
            "base": x @ anchor,
        }
        result[k] = {
            "wide": int((act < 4).sum()),
            "changed": int(((out > 0) != (wrong[-1] > 0)).sum()),
            "reprobe": int((act != wrong[-2]).sum()),
            "max_error": err,
            "arms": {
                j: l.counts((out > 0).view(-1, 2), (a > 0).view(-1, 2), y)
                for j, a in arms.items()
            },
        }
    return result


def wiring(seed):
    torch.manual_seed(seed)
    g = torch.Generator().manual_seed(seed)
    u, v = torch.linalg.qr(n.normal(2, g).T).Q.T
    models, anchor, weights = train(u, v, g)
    with torch.no_grad():
        x, y = n.general(4096, u, g)
        plain = {"initial": int(((x @ anchor > 0) == y).sum())}
        empty = torch.zeros(len(y), dtype=n.D)
        for name, model in models.items():
            a = model_score(name, model, anchor, x, empty, empty.long(), True)
            plain[name] = int(((a > 0) == y).sum())
        test = {
            name: test_case(params, n.rand(1024, g), u, v, g, models, anchor, weights)
            for name, params in CASES.items()
        }
    return {
        "seed": seed,
        "weights": {k: q.tolist() for k, q in weights.items()},
        "plain": plain,
        "test": test,
    }


def study(seeds=SEEDS):
    wires = [wiring(s) for s in seeds]
    plain = {k: sum(w["plain"][k] for w in wires) for k in wires[0]["plain"]}
    test = {}
    for k in LINEAR:
        rows = {}
        for mode in CASES:
            items = [w["test"][mode][k] for w in wires]
            rows[mode] = {
                j: sum(r[j] for r in items) for j in ("wide", "changed", "reprobe")
            }
            rows[mode]["max_error"] = max(r["max_error"] for r in items)
            rows[mode]["arms"] = l.reduce([r["arms"] for r in items])
        wins = {
            name: all(
                l.wins(r["arms"], name) for mode, r in rows.items() if mode != "blind"
            )
            for name in rows["base"]["arms"]
        }
        keep = plain[k] - plain["initial"] >= -0.005 * 4096 * len(wires)
        test[k] = {
            "rows": rows,
            "wins": wins,
            "keep": keep,
            "candidate": keep and wins["direct"],
        }
    native = test["native"]
    adapter = test["adapter"]
    return {
        "wires": wires,
        "test": test,
        "plain": plain,
        "restored": True,
        "pivot": native["keep"]
        and all(native["wins"][k] for k in ("adapter", "finetune", "generic")),
        "benefit": adapter["keep"]
        and all(adapter["wins"][k] for k in ("no_side", "late")),
    }


if __name__ == "__main__":
    print(json.dumps(study(), sort_keys=True, allow_nan=False))
