"""HAWFINCH. Paired controls and fourth cumulants for rotated commands."""

import json
from typing import NamedTuple

import torch
from rtm_repair_memodaydory_mountainstar import C, D, m, q, s
from torch.nn.functional import normalize

SEEDS = range(30301001, 30301009)
A, B, SIGMA = 1.2, 1.8, 0.8
BASE = m.Law((1 / 4, 7 / 36, 5 / 9), rho=0.5, strength=B / A)
ENV = ("usual", "active", "elliptic", "tilt", "unlinked", "shared")


class World(NamedTuple):
    axes: torch.Tensor
    law: m.Law
    noise: torch.Tensor
    shared: torch.Tensor
    linked: bool


def setup(seed, env):
    gen = torch.Generator().manual_seed(seed)
    u, v, w, z = torch.linalg.qr(torch.randn(8, 4, generator=gen, dtype=D))[0].T
    axes = torch.stack((u, v, v))
    if env == "tilt":
        axes = torch.stack((u, 0.6 * u + 0.8 * v, -0.8 * u + 0.6 * w))
    law = BASE if env != "active" else BASE._replace(c=(0.5, 0.25, 0.25))
    eye = torch.eye(8, dtype=D)
    noise = SIGMA**2 * eye
    if env == "elliptic":
        noise += 2 * torch.outer(z, z)
    shared = 2**0.5 * z if env == "shared" else z * 0
    return World(axes, law, noise, shared, env != "unlinked")


def draw(seed, n, world, a=A, b=B):
    rng = torch.Generator().manual_seed(seed)

    def rand(*shape):
        return torch.rand(n, *shape, dtype=D, generator=rng)

    def normal(k):
        return torch.randn(n, 2, k, dtype=D, generator=rng)

    law = world.law
    idx = torch.searchsorted(m.probs(law).cumsum(0)[:2], rand())
    c = C[idx]
    o = m.sign(rand())
    r = m.sign(rand())
    bits = m.sign(rand(2))
    k = m.sign(rand(), 2 * law.k - 1)
    g = m.sign(rand(), 2 * law.g - 1)
    link = (rand() < law.link).double()
    mean = m.mu(c, k, g, link) * law.rho
    reports = m.sign(rand(2), mean[:, :1])
    t = m.sign(rand(3), r[:, None] * law.rho)
    j = m.sign(rand(2), mean[:, 4:5])
    copy = rand() < 7 / 8
    j[copy, 1] = j[copy, 0]
    u, v, w = world.axes
    side = torch.stack((v, w, 0 * u))[idx]
    root = torch.linalg.cholesky(world.noise)
    shared = normal(1) * world.shared

    def signal(values, polarity, noise):
        return (
            a * values[..., None] * u
            + (b * polarity * o * c)[:, None, None]
            * values.flip(1)[..., None]
            * side[:, None]
            + noise
            + shared
        )

    x = signal(bits, 1, normal(8) @ root.T)
    other = bits if world.linked else m.sign(rand(2))
    fresh = normal(8) @ root.T
    plain = signal(other, 1, fresh)
    switched = signal(other, m.sign(rand()), fresh)
    return m.Input(x, o, t, reports), j, plain, switched, m.Truth(c, q.targets(bits, r))


def anchors(seed, n, world, a=A):
    rng = torch.Generator().manual_seed(seed)
    values = m.sign(torch.rand(n, 2, dtype=D, generator=rng))
    cov = world.noise + torch.outer(world.shared, world.shared)
    x = (
        a * values[..., None] * world.axes[0]
        + torch.randn(n, 2, 8, generator=rng, dtype=D) @ torch.linalg.cholesky(cov).T
    )
    return x, values


def sym(a, b):
    raw = a.T @ b / len(a)
    return (raw + raw.T) / 2


def cumulant(x):
    cov = sym(x, x)
    return (
        cov.trace() * cov
        + 2 * (cov @ cov)
        - sym(x, x * x.square().sum(1, keepdim=True))
    )


def moments(d, j, law):
    a, b = d.x.unbind(1)
    raw = sym(a * d.o[:, None], b)
    audited = sym(a * (d.o * j / law.rho)[:, None], b)
    return torch.stack(
        ((audited + raw) / (2 * law.c[0]), (audited - raw) / (2 * law.c[1]))
    )


def side_vectors(core, mats):
    z = mats @ core
    return z - 0.5 * (z @ core)[:, None] * core


def lift(axis, mats):
    u = normalize(axis, dim=0)
    return torch.cat((u[None], normalize(side_vectors(u, mats), dim=1)))


def estimate(d, j, plain, switched, anchor, law):
    x = d.x.flatten(0, 1)
    mats = moments(d, j[:, 0], law)
    scores = {
        "second": sym(x, x),
        "fourth": cumulant(x),
        "repeat": sym(x, plain.flatten(0, 1)),
        "switch": sym(x, switched.flatten(0, 1)),
    }
    out = {"general": lift(anchor, mats)}
    for name, matrix in scores.items():
        u = torch.linalg.eigh(matrix)[1][:, -1]
        out[name] = lift(u if u @ anchor > 0 else -u, mats)
    return out


def inputs(d, law):
    w = m.initial(law)[0].sum(-1)[(d.n > 0).sum(-1)]
    return w / w.sum(1, keepdim=True), m.route(d, law)


def readout(joint, r):
    post = joint.flatten(1).softmax(1).view_as(joint)
    prob = post.sum(1) @ ((1 + q.SIGNS) / 2)
    return s.combine(prob[..., None], r).squeeze(-1)


def inside(d, w, r, vec, prec, kind="all"):
    u, v, z = vec
    side = torch.stack((v, -z, z * 0))
    own = (d.x @ (prec @ u))[:, None, :]
    extra = (d.x.flip(1) @ (prec @ side.T)).transpose(1, 2) * d.o[:, None, None]
    state = own + extra
    cross = 2 * (side @ prec @ u)
    if kind == "remove":
        cross = cross * 0
    offset = ((side @ prec) * side).sum(1)
    joint = (
        state @ q.SIGNS.T
        + (w.log() - offset)[..., None]
        - (d.o[:, None] * cross)[..., None] * q.SIGNS.prod(1)
    )
    return readout(joint, r)


def raw(d, w, r, vec, prec):
    u, v, z = vec
    side = torch.stack((v, -z, z * 0))
    means = (
        q.SIGNS[..., None] * u
        + d.o[:, None, None, None, None]
        * q.SIGNS.flip(1)[..., None]
        * side[:, None, None, :]
    )
    residual = d.x[:, None, None] - means
    joint = -0.5 * ((residual @ prec) * residual).sum((-1, -2)) + w.log()[..., None]
    return readout(joint, r)


def verify(inside, direct):
    err = float((inside - direct).abs().max())
    assert err < 1e-9 and torch.equal(inside > 0.5, direct > 0.5)
    return err


def predict(models, plain, d, t, law, prec, focus):
    x, bits = plain
    output = {}
    simple = {}
    error = 0.0
    w, r = inputs(d, law)
    for name, vec in models.items():
        simple[name] = (2 * x @ (prec @ vec[0])).sigmoid()
        prob = inside(d, w, r, vec, prec)
        direct = raw(d, w, r, vec, prec)
        error = max(error, verify(prob, direct))
        output[name] = prob.reshape(-1, 2)
        output[name + "_direct"] = direct.reshape(-1, 2)
        output[name + "_remove"] = inside(d, w, r, vec, prec, "remove").reshape(-1, 2)
    return {
        k: {
            "general": s.grade(simple, {}, (bits + 1) / 2, error, k),
            "tool": s.grade(output, {}, t.y.reshape(-1, 2), error, k),
        }
        for k in focus
    }


def evaluate(seed, env):
    world = setup(seed, env)
    d, j, plain, switched, _ = draw(seed + 1000, 8192, world)
    x, y = anchors(seed + 2000, 8, world)
    anchor = (x * y[..., None]).mean((0, 1))
    estimates = estimate(d, j, plain, switched, anchor, world.law)
    amps = torch.tensor([[A], [B], [B]], dtype=D)
    models = {k: v * amps for k, v in estimates.items()}
    fresh, _, _, _, t = draw(seed + 3000, 2048, world)
    normal = anchors(seed + 4000, 1024, world)
    prec = torch.linalg.inv(world.noise + torch.outer(world.shared, world.shared))
    parts = predict(models, normal, fresh, t, world.law, prec, ("switch", "fourth"))
    return {
        **parts,
        "alignment": {
            k: (v * world.axes).sum(1).tolist() for k, v in estimates.items()
        },
    }


def wiring(seed):
    return {
        "seed": seed,
        "rows": {k: evaluate(seed + 10000 * i, k) for i, k in enumerate(ENV)},
    }


def study(seeds=SEEDS):
    wires = [wiring(seed) for seed in seeds]
    test = {}
    for k in ENV:
        rows = [z["rows"][k] for z in wires]
        test[k] = {
            mode: {
                r: s.summary([v[mode][r] for v in rows], mode)
                for r in ("general", "tool")
            }
            for mode in ("switch", "fourth")
        }
        test[k]["alignment"] = {
            key: sum(v["alignment"][key][0] for v in rows) / len(rows)
            for key in rows[0]["alignment"]
        }
    conditions = {"fourth": ("usual", "elliptic"), "switch": ENV[:4]}
    passes = {
        k: all(
            s.robust(test[z][k][r], "general")
            for z in cond
            for r in ("general", "tool")
        )
        for k, cond in conditions.items()
    }
    candidate = any(
        passes[k] and all(s.robust(test[z][k]["tool"], k + "_direct") for z in cond)
        for k, cond in conditions.items()
    )
    return {"wires": wires, "test": test, "passes": passes, "candidate": candidate}


if __name__ == "__main__":
    print(json.dumps(study(), sort_keys=True, separators=(",", ":")))
