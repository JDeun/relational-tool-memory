"""MOUNTAINSTAR. Learn distinct projections from interventions without command labels."""

import json
from typing import NamedTuple

import rtm_repair_memodaydory_snowcap as m
import torch
from rtm_repair_memodaydory_snowcap import C, D, b, q, s
from rtm_repair_memodaydory_sungem import disturb
from torch.nn.functional import normalize

SEEDS = range(28101001, 28101009)
A, B = 1.25, 1.75
LAWS = {k: v._replace(strength=B / A) for k, v in m.LAWS.items()}


class Model(NamedTuple):
    axes: torch.Tensor
    law: m.Law


def trial(seed, size, axes, law, tilt=0.0):
    n = 2 * size
    gen = torch.Generator().manual_seed(seed)

    def rand(*dims):
        return torch.rand(n, *dims, dtype=D, generator=gen)

    index = torch.searchsorted(m.probs(law).cumsum(0)[:2], rand())
    c = C[index]
    k = m.sign(rand(), 2 * law.k - 1)
    g = m.sign(rand(), 2 * law.g - 1)
    l = (rand() < law.link).double()
    mean = law.rho * m.mu(c, k, g, l)
    ordinary = m.sign(rand(2), mean[:, :1])
    ask = m.Device(mean, rand(5, 2))
    r = m.sign(rand())
    t = m.sign(rand(3), r[:, None] * law.rho)
    o = m.sign(rand())
    bits = m.sign(rand(2))
    u, v, w = axes
    side = torch.stack((v, w, 0 * u))[index]
    if tilt:
        side = side * (1 - tilt**2) ** 0.5 + tilt * u
    x = (
        A * bits[..., None] * u
        + (A * law.strength * o * c)[:, None, None]
        * bits.flip(1)[..., None]
        * side[:, None]
    )
    x += torch.randn(n, 2, 8, dtype=D, generator=gen)
    return m.Input(x, o, t, ordinary), ask, m.Truth(c, q.targets(bits, r))


def axes_from_checks(x, o, u, report, rho):
    # E[cross] = AB(p+ v - p- w). E[cross V/rho] = AB(p+ v + p- w).
    cross = (x * (x @ u).flip(1)[..., None]).mean(1) * o[:, None]
    left = cross.mean(0)
    right = (cross * report[:, None]).mean(0) / rho
    z = torch.stack((right + left, right - left))
    return torch.cat((u[None], normalize(z - (z @ u)[:, None] * u, dim=1)))


def prepare(seed):
    torch.manual_seed(seed)
    axes = torch.linalg.qr(torch.randn(8, 3, dtype=D))[0].T.contiguous()
    plain = q.plain(seed + 1000, 8192, axes[0])
    d, ask, _ = trial(seed + 2000, 4096, axes, LAWS["usual"])
    checks = {}

    def query(a, v):
        key = int(a[0]), int(v[0])
        assert key not in checks
        checks[key] = ask(a, v)
        return checks[key]

    fit = m.parameters(plain, d, query)
    report = (checks[4, 0] + checks[4, 1]) / 2
    learned = axes_from_checks(d.x, d.o, fit.axis, report, fit.law.rho)
    return axes, plain, Model(learned, fit.law._replace(strength=B / A))


def project(x, axes):
    return x @ axes.T


def hidden(proj, o, amp=A, scale=B):
    base = proj[:, :, 0][:, None, :]
    side = proj[:, :, 1:].transpose(1, 2).flip(-1)
    z = torch.cat((side, torch.zeros_like(base)), 1)
    return amp * base + scale * o[:, None, None] * C[:, None] * z


def components(h, r, offset=-(B**2)):
    density = h.cosh().prod(-1) * (offset * C.square()).exp()
    mean = s.combine(h.tanh()[..., None], r[:, None]).squeeze(-1)
    return density, density * mean


def direct(d, p, w):
    # Enumerate complete Gaussian residuals in raw command coordinates.
    u, v, z = p.axes
    directions = torch.stack((v, -z, u * 0))
    base = A * q.SIGNS[..., None] * u
    extra = B * q.SIGNS.flip(1)[..., None] * directions[:, None, None, :]
    mu = base + d.o[:, None, None, None, None] * extra
    ll = -0.5 * (d.x[:, None, None] - mu).square().sum((-1, -2))
    post = (ll + w.log()[..., None]).flatten(1).softmax(1).view_as(ll)
    prob = post.sum(1) @ ((1 + q.SIGNS) / 2)
    return s.combine(prob[..., None], m.route(d, p.law)).squeeze(-1)


def expanded(proj, o, r, w, amp=A, scale=B, offset=-(B**2)):
    y = proj[:, :, 1:].transpose(1, 2)
    side = torch.cat((y, torch.zeros_like(y[:, :1])), 1)
    scores = amp * (proj[:, :, 0] @ q.SIGNS.T)[:, None] + scale * o[:, None, None] * C[
        :, None
    ] * (side @ q.SIGNS.flip(1).T)
    v = scores + (offset * C.square() + w.log())[..., None]
    joint = v.flatten(1).softmax(1).view_as(v)
    prob = joint.sum(1) @ ((q.SIGNS + 1) / 2)
    return s.combine(prob[..., None], r).squeeze(-1)


def agree(x, y):
    err = float((x - y).abs().max())
    assert err < 1e-9 and torch.equal(x > 0.5, y > 0.5)
    return err


def episode(seed, size, axes, p, law):
    d, ask, t = trial(seed, size, axes, law)
    proj = project(d.x, p.axes)
    comp = components(hidden(proj, d.o), m.route(d, p.law))
    tab = m.table(p.law)
    acts, skip = m.plan(d, comp, tab, 1 / 256)
    assert torch.equal(acts, m.plan(d, comp, tab, 1 / 256, early=False)[0])
    return d, m.collect(ask, acts), t, proj, skip


def trace(d, log, p):
    def state(data):
        w = m.belief(data, log, p.law)
        h = hidden(project(data.x, p.axes), data.o)
        den, num = components(h, m.route(data, p.law))
        mix = w * den
        mix = mix / mix.sum(1, keepdim=True)
        prob = m.marginal((den, num), w)
        return w, h, mix, prob, prob > 0.5

    bad = disturb(d)
    orig = state(bad)
    clean = state(d)
    for ref in (clean, orig, clean):
        bad = disturb(bad)
        assert all(torch.equal(a, z) for a, z in zip(ref, state(bad), strict=True))
    assert all(torch.equal(a[1::2], z[1::2]) for a, z in zip(orig, clean, strict=True))
    assert torch.equal(orig[1], clean[1])
    return (
        orig[-2],
        clean[-2],
        {
            k: int((a != z).reshape(len(d.x), -1).any(1).sum())
            for k, a, z in zip(
                ("memory", "hidden", "mix", "score", "answer"), orig, clean, strict=True
            )
        },
    )


def evaluate(d, log, t, proj, skip, p, known):
    r = m.route(d, p.law)
    w = m.belief(d, log, p.law)
    comp = components(hidden(proj, d.o), r)
    before = m.Log(-torch.ones_like(log.actions), torch.zeros_like(log.received))
    prior = m.belief(d, before, p.law)
    bad, clean, change = trace(d, log, p)
    pred = {
        "inside": clean,
        "before": m.marginal(comp, prior),
        "direct": direct(d, p, w),
        "expanded": expanded(proj, d.o, r, w),
        "known": direct(d, known, m.belief(d, log, known.law)),
        "removed": m.marginal(components(hidden(proj, d.o, scale=0.0), r, 0.0), w),
        "inverse": m.marginal(components(hidden(proj, -d.o), r), w),
        "uniform": m.marginal(comp, torch.ones_like(w)),
        "single": m.marginal(comp, torch.nn.functional.one_hot(w.argmax(-1), 3)),
        "fixed_v": m.marginal(components(hidden(proj[:, :, [0, 1, 1]], d.o), r), w),
        "fixed_w": m.marginal(components(hidden(proj[:, :, [0, 2, 2]], d.o), r), w),
        "late": (1 + ((comp[1] / comp[0]) * w).sum(1)) / 2,
    }
    err = max(agree(clean, pred[k]) for k in ("direct", "expanded"))
    rows = s.grade(
        {k: v.view(-1, 2) for k, v in pred.items()},
        {"inside": bad.view(-1, 2)},
        t.y.view(-1, 2),
        err,
        "inside",
    )
    visits = {k: int((log.actions == j).sum()) for j, k in enumerate(m.KINDS)}
    cost = (
        sum(v * float(price) for v, price in zip(visits.values(), m.PRICE, strict=True))
        / 256
    )
    by = {
        str(int(c)): {
            "n": int((t.c == c).sum()),
            "hits": {
                k: int((((a > 0.5) == t.y.bool()) & (t.c == c)).sum())
                for k, a in pred.items()
            },
        }
        for c in C
    }
    return {
        **rows,
        "events": visits,
        "skip": skip,
        "cost": cost,
        "change": change,
        "by_relation": by,
    }


def wiring(seed):
    axes, _, p = prepare(seed)
    rows = {}
    for j, (name, law) in enumerate(LAWS.items()):
        args = episode(seed + 20000 + j * 1000, 1024, axes, p, law)
        rows[name] = evaluate(*args, p, Model(axes, law))
    return {
        "seed": seed,
        "params": p.law._asdict(),
        "cosines": (p.axes * axes).sum(1).tolist(),
        "rows": rows,
    }


def study(seeds=SEEDS):
    wires = [wiring(seed) for seed in seeds]
    test = {}
    for k in LAWS:
        rows = [z["rows"][k] for z in wires]
        res = s.summary(rows, "inside")
        res.update(
            {
                name: b.total([row[name] for row in rows])
                for name in ("events", "change", "by_relation")
            }
        )
        for name in ("skip", "cost"):
            res[name] = sum(z[name] for z in rows)
        test[k] = res
    wins = {
        k: all(s.robust(z, k) for z in test.values())
        for k in test["usual"]["arms"]
        if k not in ("inside", "known")
    }
    return {
        "wires": wires,
        "test": test,
        "beats": wins,
        "information": wins["removed"],
        "candidate": all(wins.values()),
        "restored": True,
    }


if __name__ == "__main__":
    print(json.dumps(study(), sort_keys=True, separators=(",", ":")))
