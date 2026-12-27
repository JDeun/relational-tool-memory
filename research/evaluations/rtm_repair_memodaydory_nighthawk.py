"""NIGHTHAWK. A stateful address interpreter and an unrestricted algebraic reference."""

import json
from typing import NamedTuple

import rtm_repair_memodaydory_leaftosser as l
import torch
from torch import nn
from torch.nn import functional as F

D = torch.float64
SEEDS = range(32901001, 32901009)
MODES = ("standard", "weak", "reverse", "blind", "repeat")
LEARN = ("adapter", "finetune", "native", "generic", "late")
LINEAR = LEARN[:3]
REL = torch.arange(8)


class Facts(NamedTuple):
    start: torch.Tensor
    tables: torch.Tensor
    commands: torch.Tensor
    history: torch.Tensor
    law: torch.Tensor
    copies: bool


def rand(n, g):
    return torch.randint(8, (n,), generator=g)


def normal(n, g):
    return torch.randn((n, 8), generator=g, dtype=D)


def general(n, u, g):
    b = 2 * torch.randint(2, (n,), generator=g) - 1
    return normal(n, g) + b[:, None] * u, b > 0


def reports(r, mode, g):
    rate = {"weak": 0.375, "blind": 0.125}.get(mode, 0.75)
    h = torch.randint(8, (len(r), 3), generator=g)
    missed = torch.rand(h.shape, generator=g, dtype=D) >= rate
    error = missed.long() * torch.randint(1, 8, h.shape, generator=g)
    actual = h ^ r[:, None]
    report = actual ^ error ^ int(mode == "reverse")
    events = torch.stack((h, report), -1)
    if mode == "repeat":
        events = events[:, :1].expand(-1, 3, -1).clone()
    return events


def law(mode, g):
    truth = rand(512, g)
    controls = reports(truth, mode, g)
    if mode == "repeat":
        controls = controls[:, :1]
    err = controls[:, :, 0] ^ controls[:, :, 1] ^ truth[:, None]
    cnt = torch.bincount(err.flatten(), minlength=8).double() + 1
    return cnt / cnt.sum()


def belief(events, freq, copies):
    values = events[:, :, 0] ^ events[:, :, 1]
    if copies:
        values = values[:, :1]
    mass = freq[values[:, :, None] ^ REL].prod(1)
    return mass / mass.sum(1, keepdim=True)


def trace(start, tables):
    keys = start[:, None] ^ REL
    path = [keys]
    for table in tables.unbind(1):
        keys = table.gather(1, keys)
        path.append(keys)
    return path


def signbit(address):
    return ((address % 2) * 2 - 1).double()


def generate(n, u, v, mode, g):
    freq = law(mode, g)
    r = rand(n, g)
    log = reports(r, mode, g)
    start = rand(2 * n, g)
    tables = torch.rand((2 * n, 3, 8), generator=g, dtype=D).argsort(2)
    # Construct all terminal signs and orientations without consulting r.
    prior = REL.expand(len(start), 8)
    for table in tables[:, 1:].unbind(1):
        prior = torch.empty_like(prior).scatter_(1, table, prior)
    b = torch.randint(2, prior.shape, generator=g) * 2 - 1
    commands = normal(16 * n, g).view(-1, 8, 8) + b[:, :, None] * (
        u + 1.25 * signbit(prior)[:, :, None] * v
    )
    data = Facts(start, tables, commands, log, freq, mode == "repeat")
    addr = start ^ r.repeat_interleave(2)
    for t in tables.unbind(1):
        addr = t[torch.arange(len(start)), addr]
    y = b[torch.arange(len(start)), addr].view(-1, 2) > 0
    return data, y


def encode(data):
    path = trace(data.start, data.tables)
    x = data.commands.gather(1, path[-1][:, :, None].expand(-1, -1, 8))
    return x, signbit(path[1]), path


def terms(x, g, model):
    u, v = model
    return (2 * ((x @ u) + g * (x @ v))).sigmoid()


def net(width):
    return nn.Sequential(
        nn.Linear(width, 16, dtype=D), nn.Tanh(), nn.Linear(16, 1, dtype=D)
    )


def mlp(x, g, u, model, name):
    z = x if name == "generic" else (x @ u)[..., None]
    return model(torch.cat((z, g[..., None]), -1)).squeeze(-1).sigmoid()


def train(g, gen, data, y):
    xs, ys = gen
    init = (xs * (ys.double() * 2 - 1)[:, None]).mean(0)
    noisy = normal(2, g) / 8
    params = {
        "adapter": (init, nn.Parameter(torch.zeros_like(init))),
        "finetune": (nn.Parameter(init.clone()), nn.Parameter(torch.zeros_like(init))),
        "native": tuple(nn.Parameter(v) for v in noisy),
        "generic": net(9),
        "late": net(2),
    }
    paths, sides, _ = encode(data)
    p = belief(data.history, data.law, data.copies).repeat_interleave(2, 0)
    # Four fixed passes over 4,096 independent general examples and 4,096 tool questions.
    batches = [
        (a, b)
        for _ in range(4)
        for a, b in zip(
            torch.randperm(len(xs), generator=g).split(256),
            torch.randperm(len(p), generator=g).split(256),
            strict=True,
        )
    ]
    for name, model in params.items():
        variables = (
            [z for z in model if z.requires_grad]
            if name in LINEAR
            else list(model.parameters())
        )
        opt = torch.optim.Adam(variables, lr=0.08, foreach=False)
        for a, b in batches:
            if name in LINEAR:
                score = terms(paths[b], sides[b], model)
                plain = (2 * (xs[a] @ model[0])).sigmoid()
            else:
                score = mlp(paths[b], sides[b], init, model, name)
                plain = mlp(xs[a], torch.zeros_like(ys[a], dtype=D), init, model, name)
            probability = (score * p[b]).sum(1)
            loss = (
                F.binary_cross_entropy(
                    probability.clamp(1e-14, 1 - 1e-14), y.flatten()[b].double()
                )
                + F.binary_cross_entropy(plain, ys[a].double())
            ) / 2
            opt.zero_grad()
            loss.backward()
            opt.step()
    return params, init


def direct(data, p, model):
    # No intermediate memory writes. Evaluate the eight explicit hypotheses.
    u, v = model
    row = torch.arange(len(data.start))
    total = torch.zeros_like(row, dtype=D)
    for value in range(8):
        a = data.tables[row, 0, data.start ^ value]
        b = data.tables[row, 1, a]
        c = data.tables[row, 2, b]
        x = data.commands[row, c]
        total += (
            p[:, value] * ((x * (u + signbit(a)[:, None] * v)).sum(-1) * 2).sigmoid()
        )
    return total


def rewrite(history):
    other = history.clone()
    other[:, 0, 1] ^= 1
    return other


def memory(data, hist, model):
    p = belief(hist, data.law, data.copies).repeat_interleave(2, 0)
    # A memory update is propagated through each permutation. Preserve the sign
    # acquired after the first command; permutation keys cannot collide.
    z = torch.zeros_like(p).scatter_(1, data.start[:, None] ^ REL, p)
    states = [p, z]
    for i, t in enumerate(data.tables.unbind(1)):
        z = torch.zeros_like(z).scatter_(1, t, z)
        if i == 0:
            side = signbit(REL.expand_as(z))
        else:
            side = torch.zeros_like(side).scatter_(1, t, side)
        states.extend((z, side))
    score = (z * terms(data.commands, side, model)).sum(1)
    return (*states, score, score > 0.5)


def verify(data, model):
    logs = data.history
    a = memory(data, logs, model)
    b = memory(data, rewrite(logs), model)
    errors = []
    h = rewrite(logs)
    for target in (a, b, a):
        h = rewrite(h)
        rebuilt = memory(data, h, model)
        assert all(torch.equal(s, t) for s, t in zip(target, rebuilt, strict=True))
        alt = direct(data, rebuilt[0], model)
        errors.append(float((alt - rebuilt[-2]).abs().max()))
        assert errors[-1] < 1e-12 and torch.equal(alt > 0.5, rebuilt[-1])
    return a, b, max(errors)


def general_test(models, init, gen):
    x, y = gen
    out = {"initial": int(((x @ init > 0) == y).sum())}
    for name, m in models.items():
        pred = (
            x @ m[0] > 0
            if name in LINEAR
            else mlp(x, torch.zeros(len(x), dtype=D), init, m, name) > 0.5
        )
        out[name] = int((pred == y).sum())
    return out


def evaluate(models, init, data, y):
    x, g, _path = encode(data)
    p = belief(data.history, data.law, data.copies).repeat_interleave(2, 0)
    naive = belief(data.history, data.law, False).repeat_interleave(2, 0)
    stack = {name: verify(data, models[name]) for name in LINEAR}
    preds = {name: val[0][-1] for name, val in stack.items()}
    for name in ("generic", "late"):
        preds[name] = (p * mlp(x, g, init, models[name], name)).sum(1) > 0.5
    preds["base"] = x[:, 0] @ init > 0
    output = {}
    for name, (clean, bad, err) in stack.items():
        model = models[name]
        u, v = model
        vals = terms(x, g, model)

        def agg(w, z):
            return (w * z).sum(1) > 0.5

        paths = {
            **preds,
            "direct": direct(data, p, model) > 0.5,
            "no_side": agg(p, terms(x, g, (u, v * 0))),
            "wrong_side": agg(p, terms(x, -g, model)),
            "no_memory": vals.mean(1) > 0.5,
            "wrong_memory": agg(p[:, REL ^ 1], vals),
            "repeated": agg(naive, vals),
            "hard": vals.gather(1, p.argmax(1)[:, None])[:, 0] > 0.5,
            "corrupt": bad[-1],
        }
        assert torch.equal(clean[-1], agg(p, vals))
        output[name] = {
            "max_error": err,
            "changed": int((clean[-1] != bad[-1]).sum()),
            "state_changes": int((clean[2] != bad[2]).any(1).sum()),
            "arms": {
                k: l.counts(clean[-1].view(-1, 2), z.view(-1, 2), y)
                for k, z in paths.items()
            },
        }
    return output


def wiring(seed):
    torch.manual_seed(seed)
    g = torch.Generator().manual_seed(seed)
    u, v = torch.linalg.qr(normal(2, g).T).Q.T
    gen = general(4096, u, g)
    models, init = train(g, gen, *generate(2048, u, v, "standard", g))
    with torch.no_grad():
        plain = general_test(models, init, general(4096, u, g))
        test = {k: evaluate(models, init, *generate(1024, u, v, k, g)) for k in MODES}
    return {"seed": seed, "general": plain, "test": test}


def study(seeds=SEEDS):
    wires = [wiring(seed) for seed in seeds]
    plain = {
        name: sum(w["general"][name] for w in wires) for name in wires[0]["general"]
    }
    test = {}
    for name in LINEAR:
        rows = {}
        for k in MODES:
            v = [w["test"][k][name] for w in wires]
            rows[k] = {
                "arms": l.reduce([r["arms"] for r in v]),
                "changed": sum(r["changed"] for r in v),
                "state_changes": sum(r["state_changes"] for r in v),
                "max_error": max(r["max_error"] for r in v),
            }
        beats = {
            n: all(l.wins(r["arms"], n) for r in rows.values())
            for n in rows["standard"]["arms"]
        }
        preserved = plain[name] - plain["initial"] >= -0.005 * 4096 * len(wires)
        test[name] = {
            "rows": rows,
            "beats": beats,
            "preserved": preserved,
            "candidate": preserved and beats["direct"],
        }
    native = test["native"]
    pivot = native["preserved"] and all(
        native["beats"][k] for k in ("adapter", "finetune", "generic", "late")
    )
    contrib = all(test["adapter"]["beats"][k] for k in ("no_side", "late"))
    return {
        "general": plain,
        "test": test,
        "wires": wires,
        "pivot": pivot,
        "contribution": contrib,
        "restored": True,
    }


if __name__ == "__main__":
    print(json.dumps(study(), sort_keys=True, allow_nan=False))
