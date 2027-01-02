"""WHITESTART. Recover gains, directions and noise from the same linked controls."""

import json
from typing import NamedTuple

import rtm_repair_memodaydory_hawfinch as h
import torch
from rtm_repair_memodaydory_hawfinch import C, D, m, s
from torch.nn.functional import normalize

SEEDS = range(30501001, 30501009)
BASE = h.BASE._replace(c=(0.4, 0.2, 0.4))
ENV = ("usual", "low_erase", "low_reverse", "absent", "partial", "weak")
PROBS = {
    "low_erase": (0.5, 31 / 64, 1 / 64),
    "low_reverse": (0.5, 1 / 64, 31 / 64),
    "absent": (0.6, 0.0, 0.4),
}


class Design(NamedTuple):
    world: h.World
    a: float
    b: float
    rate: float


class Model(NamedTuple):
    vec: torch.Tensor
    cov: torch.Tensor
    law: m.Law


class Sample(NamedTuple):
    data: m.Input
    j: torch.Tensor
    other: torch.Tensor
    polarity: torch.Tensor
    link: torch.Tensor


def design(seed, kind):
    gen = torch.Generator().manual_seed(seed)

    def rand(n):
        return torch.rand(n, generator=gen, dtype=D)

    def rotate():
        return torch.linalg.qr(torch.randn(8, 8, generator=gen, dtype=D))[0]

    u, v, w = rotate()[:3]

    def lean(axis, cos):
        return u * cos + axis * (1 - cos**2).sqrt()

    t = rand(2) * 1.6 - 0.8
    axes = torch.stack((u, lean(v, t[0]), lean(w, t[1])))
    basis = rotate()
    sig = 0.65 + 0.35 * rand(8)
    cov = (basis * sig.square()) @ basis.T
    a, b = 1 + 0.5 * float(rand(1).item()), 1.3 + 0.7 * float(rand(1).item())
    law = BASE._replace(c=PROBS.get(kind, BASE.c), strength=b / a)
    world = h.World(axes, law, cov, torch.zeros_like(u), True)
    return Design(world, a, b, {"partial": 0.75, "weak": 0.25}.get(kind, 1.0))


def calibration(seed, config, n=8192):
    g = torch.Generator().manual_seed(seed)

    def rand(*dims):
        return torch.rand(n, *dims, generator=g, dtype=D)

    world, a, b, rate = config
    law = world.law
    index = torch.searchsorted(m.probs(law).cumsum(0)[:2], rand())
    c = C[index]
    u, v, w = world.axes
    side = torch.stack((v, w, 0 * u))[index]
    root = torch.linalg.cholesky(world.noise)
    o = m.sign(rand())
    r = m.sign(rand())
    t = m.sign(rand(3), r[:, None] * law.rho)
    means = m.mu(
        c,
        m.sign(rand(), 2 * law.k - 1),
        m.sign(rand(), 2 * law.g - 1),
        (rand() < law.link).double(),
    )
    reports = m.sign(rand(2), law.rho * means[:, :1])
    j = m.sign(rand(), c * law.rho)
    link = rand() < rate
    polarity = m.sign(rand())
    bits = m.sign(rand(2))
    other = torch.where(link[:, None], bits, m.sign(rand(2)))

    def signal(q, z):
        noise = torch.randn(n, 2, 8, generator=g, dtype=D) @ root.T
        return (
            a * q[..., None] * u
            + (b * o * c * z)[:, None, None] * q.flip(1)[..., None] * side[:, None]
            + noise
        )

    return Sample(
        m.Input(signal(bits, 1.0), o, t, reports),
        j,
        signal(other, polarity),
        polarity,
        link,
    )


def moments(batch, mask, rho):
    d = batch.data
    x = d.x[mask].flatten(0, 1)
    y = batch.other[mask].flatten(0, 1)
    polarity = batch.polarity[mask].repeat_interleave(2)
    P = h.sym(x, y)
    V = h.sym(x * polarity[:, None], y)
    L = h.sym(d.x.flatten(0, 1), d.x.flatten(0, 1))
    l, r = d.x.unbind(1)
    t = h.sym(l * d.o[:, None], r)
    z = h.sym(l * (d.o * batch.j / rho)[:, None], r)
    return P, V, L, torch.stack((z + t, z - t)) / 2


def clip(cov):
    val, axes = torch.linalg.eigh(cov)
    return (axes * val.clamp_min(0.05)) @ axes.T


def recover(parts, anchor, base=BASE, use_anchor=False):
    P, V, L, mats = parts
    values, axes = torch.linalg.eigh(P)
    a = values[-1].clamp_min(0.05).sqrt()
    u = axes[:, -1]
    if use_anchor:
        u = normalize(anchor, dim=0)
    elif u @ anchor < 0:
        u = -u
    z = h.side_vectors(u, mats / a)
    norm = z.norm(dim=1)
    b = V.trace().clamp_min(0.05) / norm.sum().clamp_min(0.01)
    active = norm / b
    prior = torch.cat((active, (1 - active.sum()).view(1))).clamp_min(0.01)
    law = base._replace(c=tuple((prior / prior.sum()).tolist()), strength=float(b / a))
    vec = torch.cat(((a * u)[None], b * normalize(z, dim=1)))
    return Model(vec, clip(L - P - V), law)


def models(seed, config):
    batch = calibration(seed, config)
    x, y = h.anchors(seed + 100, 8, config.world, config.a)
    anchor = (x * y[..., None]).mean((0, 1))
    parts = moments(batch, batch.link, BASE.rho)
    paired = recover(parts, anchor)
    naive = recover(moments(batch, torch.ones_like(batch.link), BASE.rho), anchor)
    simple = recover(parts, anchor, use_anchor=True)
    isotropic = paired._replace(cov=paired.cov.trace() / 8 * torch.eye(8, dtype=D))
    return {
        "paired": paired,
        "ignore": naive,
        "general": simple,
        "isotropic": isotropic,
    }, int(batch.link.sum())


def target(seed, config, env):
    world, a, b, _ = config
    if env == "absent":
        world = world._replace(law=world.law._replace(c=BASE.c))
    d, _, _, _, truth = h.draw(seed, 2048, world, a, b)
    normal = h.anchors(seed + 100, 1024, world, a)
    vec = world.axes * torch.tensor([a, b, b], dtype=D)[:, None]
    return d, truth, normal, Model(vec, world.noise, world.law)


def report(model, d, normal):
    prec = torch.linalg.inv(model.cov)
    w, r = h.inputs(d, model.law)
    p = h.inside(d, w, r, model.vec, prec)
    direct = h.raw(d, w, r, model.vec, prec)
    prob = (2 * normal @ (prec @ model.vec[0])).sigmoid()
    return p, prob, direct, h.verify(p, direct)


def evaluate(seed, env):
    config = design(seed, env)
    nets, count = models(seed + 1000, config)
    d, t, (x, bits), true = target(seed + 3000, config, env)
    nets["known"] = true
    simple = {}
    output = {}
    errors = {}
    err = 0.0
    for k, model in nets.items():
        p, simple[k], direct, e = report(model, d, x)
        output[k] = p.reshape(-1, 2)
        output[k + "_direct"] = direct.reshape(-1, 2)
        err = max(err, e)
        errors[k] = {
            "gains": model.vec.norm(dim=1).tolist(),
            "prior": model.law.c,
            "alignment": (normalize(model.vec, dim=1) * config.world.axes)
            .sum(1)
            .tolist(),
            "cov_error": float((model.cov - true.cov).norm()),
        }
    model = nets["paired"]
    prec = torch.linalg.inv(model.cov)
    w, r = h.inputs(d, model.law)
    output["remove_cross"] = h.inside(d, w, r, model.vec, prec, "remove").view(-1, 2)
    no_side = model.vec.clone()
    no_side[1:] = 0
    output["removed"] = h.inside(d, w, r, no_side, prec).view(-1, 2)
    return {
        "linked": count,
        "fits": errors,
        "general": s.grade(simple, {}, (bits + 1) / 2, err, "paired"),
        "tool": s.grade(output, {}, t.y.view(-1, 2), err, "paired"),
    }


def wiring(seed):
    return {
        "seed": seed,
        "rows": {k: evaluate(seed + 10000 * j, k) for j, k in enumerate(ENV)},
    }


def study(seeds=SEEDS):
    wires = [wiring(seed) for seed in seeds]
    test = {}
    for k in ENV:
        rows = [z["rows"][k] for z in wires]
        test[k] = {
            mode: s.summary([r[mode] for r in rows], "paired")
            for mode in ("general", "tool")
        }
        test[k]["alignment"] = [
            sum(v["fits"]["paired"]["alignment"][i] for v in rows) / len(rows)
            for i in range(3)
        ]
        test[k]["linked"] = sum(v["linked"] for v in rows)
    gains = {
        k: all(s.robust(test[k][kind], "general") for kind in ("general", "tool"))
        for k in ("usual", "low_erase")
    }
    links = {k: s.robust(test[k]["tool"], "ignore") for k in ("partial", "weak")}
    passed = all(gains.values()) and all(links.values())
    return {
        "wires": wires,
        "test": test,
        "gains": gains,
        "links": links,
        "passed": passed,
        "candidate": passed
        and all(s.robust(r["tool"], "paired_direct") for r in test.values()),
    }


if __name__ == "__main__":
    print(json.dumps(study(), sort_keys=True, separators=(",", ":")))
