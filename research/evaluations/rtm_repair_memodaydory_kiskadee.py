"""KISKADEE. A small frozen Dory2 prefix, with uncertain learned relation writes."""

import json

import rtm_repair_memodaydory_leaftosser as l
import torch
from rtm_repair_memodaydory_model import Dory, recurrent
from rtm_repair_memodaydory_wake import fixture
from torch.nn.functional import normalize

SEEDS = range(34701001, 34701009)
MODES = {"good": 0.75, "weak": 0.625, "blind": 0.5, "reverse": 0.25}
D = torch.float64


def signs(n, g):
    return 2 * torch.randint(2, (n,), generator=g).double() - 1


def observations(truth, p, g):
    polarity = signs(len(truth), g)
    flipped = torch.rand(len(truth), generator=g, dtype=D) >= p
    read = polarity * truth * torch.where(flipped, -1, 1)
    return polarity * read


def inputs(net, u, v, side, g):
    count = len(side)
    ids = torch.randint(1, 32, (count, 2), generator=g)
    context = net.w["model.embed_tokens.weight"][ids]
    y = signs(count, g)
    x = (u + v * side[:, None]) * y[:, None] + torch.randn(
        (count, 8), generator=g, dtype=D
    )
    return torch.cat((context, x[:, None]), 1), y


def basis(x, y, g):
    center = x.mean(0)
    a = normalize(((x - center) * y[:, None]).mean(0), dim=0)
    b = ((x - center) * (y * g)[:, None]).mean(0)
    b = 2 * normalize(b - a * (a @ b), dim=0)
    return center, a, b


def fit(net, x, y, g):
    out = []
    for j in range(6):
        out.append(basis(x[:, -1], y, g))
        if j < 5:
            x = net.layer(x, j)
    return out


def projections(z, ref):
    c, a, b = ref
    return (z - c) @ a, (z - c) @ b


def decode(z, ref, lam):
    t, r = projections(z, ref)
    return t + torch.atanh(lam * r.tanh())


def explicit(z, ref, lam):
    t, r = projections(z, ref)
    return (1 + lam) * torch.sinh(t + r) + (1 - lam) * torch.sinh(t - r)


def write(x, ref, lam, factor, linear):
    _, v = projections(x[:, -1], ref)
    delta = lam * v if linear else torch.atanh(lam * v.tanh())
    out = x.clone()
    out[:, -1] += factor * delta[:, None] * ref[1]
    return out


def run(net, x, refs, lam, where, linear=False):
    states = []
    for j in range(5):
        if j in where:
            x = write(x, refs[j], lam, 1 / len(where), linear)
        x = net.layer(x, j)
        states.append(x)
    t, _ = projections(x[:, -1], refs[-1])
    return (*states, t)


def check(a, b):
    assert all(torch.equal(x, y) for x, y in zip(a, b, strict=True))


def trial(net, u, v, refs, p, g):
    calibration = signs(512, g)
    read = observations(calibration, p, g)
    reliability = float((calibration * read).sum()) / 514
    side = signs(256, g)
    lam = (reliability * observations(side, p, g)).repeat_interleave(2)
    x, y = inputs(net, u, v, side.repeat_interleave(2), g)
    clean = run(net, x, refs, lam, [0])
    bad = run(net, x, refs, -lam, [0])
    current = -lam
    for ref in (clean, bad, clean):
        current = -current
        check(run(net, x, refs, current, [0]), ref)
    base = run(net, x, refs, lam, [])
    t, z = projections(x[:, -1], refs[0])
    arms = {
        "early": clean[-1],
        "inverted": bad[-1],
        "none": base[-1],
        "middle": run(net, x, refs, lam, [2])[-1],
        "late": run(net, x, refs, lam, [4])[-1],
        "twice": run(net, x, refs, lam, [0, 4])[-1],
        "linear": run(net, x, refs, lam, [0], True)[-1],
        "output": decode(base[-2][:, -1], refs[-1], lam),
        "direct": decode(x[:, -1], refs[0], lam),
        "enumerated": explicit(x[:, -1], refs[0], lam),
        "raw": t,
        "raw_linear": t + lam * z,
    }
    assert torch.equal(arms["direct"] > 0, arms["enumerated"] > 0)
    assert all(torch.isfinite(v).all() for v in arms.values())
    pred = (arms["early"] > 0).view(-1, 2)
    target = (y > 0).view(-1, 2)
    return {
        "estimate": reliability,
        "changed": int(((clean[-1] > 0) != (bad[-1] > 0)).sum()),
        "movement": [
            int((a != b).any(-1).any(-1).sum())
            for a, b in zip(clean[:-1], bad[:-1], strict=True)
        ],
        "arms": {
            name: l.counts(pred, (val > 0).view(-1, 2), target)
            for name, val in arms.items()
        },
    }


@torch.inference_mode()
def wiring(seed):
    cfg, w, _ = fixture(seed, rows=1, length=3)
    net = Dory(cfg, w, recurrent)
    g = torch.Generator().manual_seed(seed + 100)
    u, b = torch.linalg.qr(torch.randn((8, 2), generator=g, dtype=D)).Q.T
    v = 2 * b
    side = signs(2048, g)
    x, y = inputs(net, u, v, side, g)
    refs = fit(net, x, y, side)
    zero = torch.zeros(512, dtype=D)
    general, plain = inputs(net, u, v, zero, g)
    base = run(net, general, refs, zero, [])
    for where in ([0], [2], [4], [0, 4]):
        check(run(net, general, refs, zero, where), base)
    test = {k: trial(net, u, v, refs, p, g) for k, p in MODES.items()}
    return {
        "seed": seed,
        "general": int(((base[-1] > 0) == (plain > 0)).sum()),
        "test": test,
    }


def study(seeds=SEEDS):
    wires = [wiring(s) for s in seeds]
    test = {}
    for k in MODES:
        rows = [w["test"][k] for w in wires]
        test[k] = {
            "arms": l.reduce([r["arms"] for r in rows]),
            "changed": sum(z["changed"] for z in rows),
            "movement": [
                sum(t) for t in zip(*(z["movement"] for z in rows), strict=True)
            ],
        }
    wins = {
        name: all(l.wins(r["arms"], name) for k, r in test.items() if k != "blind")
        for name in test["good"]["arms"]
    }
    positive = wins["none"] and wins["linear"]
    return {
        "test": test,
        "wires": wires,
        "restored": True,
        "preserved": True,
        "general": sum(w["general"] for w in wires),
        "wins": wins,
        "benefit": positive,
        "candidate": positive
        and all(
            wins[k] for k in ("direct", "raw", "raw_linear", "output", "enumerated")
        ),
    }


if __name__ == "__main__":
    print(json.dumps(study(), sort_keys=True, allow_nan=False))
