"""SNOWCAP. Device-specific interference under persistent calibration failures."""

import json
import math
from itertools import product
from typing import NamedTuple

import rtm_repair_memodaydory_shrikebill as q
import torch
from rtm_repair_memodaydory_shrikebill import b, s

D = torch.float64
C = torch.tensor([1.0, -1.0, 0.0], dtype=D)
FAULTS = torch.tensor(list(product((1, -1), (1, -1), (1, 0))), dtype=D)
PRICE = torch.tensor([1.0, 1.0, 1.0, 1.0, 3.0], dtype=D)
KINDS = "NEGLV"
SEEDS = range(26101001, 26101009)
TOL = 1e-12


class Law(NamedTuple):
    c: tuple = (0.5, 0.25, 0.25)
    k: float = 0.75
    g: float = 0.75
    link: float = 0.75
    rho: float = 9 / 16
    strength: float = 0.8


LAWS = {
    "usual": Law(),
    "reverse": Law((0.25, 0.5, 0.25)),
    "erase": Law((0.25, 0.25, 0.5)),
    "fault": Law(k=0.5, g=0.5, link=0.5),
    "noise": Law(rho=3 / 8),
}


class Params(NamedTuple):
    axis: torch.Tensor
    law: Law


class Input(NamedTuple):
    x: torch.Tensor
    o: torch.Tensor
    t: torch.Tensor
    n: torch.Tensor


class Truth(NamedTuple):
    c: torch.Tensor
    y: torch.Tensor


class Log(NamedTuple):
    actions: torch.Tensor
    received: torch.Tensor


def probs(law):
    return torch.tensor(law.c, dtype=D)


def mu(c, k, g, link):
    return torch.stack((c * k * g * link, k, g, 2 * link - 1, c), -1)


def sign(u, mean=0.0):
    return 2 * (u < (1 + mean) / 2).double() - 1


class Device:
    def __init__(self, means, draw):
        self._means = means
        self._draw = draw

    def __call__(self, a, visit):
        # Unselected events are kept private. Forced visits start after the two N's.
        i = torch.where(a >= 0)[0]
        answer = self._means.new_zeros(len(a))
        answer[i] = sign(self._draw[i, a[i], visit[i]], self._means[i, a[i]])
        return answer


def trial(seed, size, axis, law=LAWS["usual"]):
    n = size * 2
    rng = torch.Generator().manual_seed(seed)

    def draw(*dims):
        return torch.rand(n, *dims, generator=rng, dtype=D)

    c = C[torch.searchsorted(probs(law).cumsum(0)[:2], draw())]
    k = sign(draw(), 2 * law.k - 1)
    g = sign(draw(), 2 * law.g - 1)
    link = (draw() < law.link).double()
    means = mu(c, k, g, link) * law.rho
    ordinary = sign(draw(2), means[:, 0:1])
    ask = Device(means, draw(5, 2))
    r = sign(draw())
    t = sign(draw(3), r[:, None] * law.rho)
    o = sign(draw())
    bits = sign(draw(2))
    alpha = (o * c * law.strength)[:, None]
    x = 1.25 * (bits + bits.flip(1) * alpha)[..., None] * axis + torch.randn(
        n, 2, 8, dtype=D, generator=rng
    )
    return Input(x, o, t, ordinary), ask, Truth(c, q.targets(bits, r))


def parameters(plain, d, ask):
    chosen = s.combine(plain.x, plain.mean)
    u = (chosen * (2 * plain.y - 1)[..., None]).mean((0, 1))
    u = u / u.norm()

    def check(j, visit=0):
        return ask(torch.full((len(d.o),), j), torch.full((len(d.o),), visit))

    rho = float((d.t * d.t.roll(1, 1)).mean().clamp(0.01, 0.99).sqrt())
    a, beta = check(4), check(4, 1)
    v = (a + beta) / 2
    m = v.mean() / rho
    nz = (a * beta).mean().div(rho**2).clamp(0.05, 0.99)
    prior = torch.stack(((nz + m) / 2, (nz - m) / 2, 1 - nz)).clamp_min(0.01)
    p = tuple((prior / prior.sum()).tolist())

    def binary(j):
        raw = (check(j).mean() / rho + 1) / 2
        weights = torch.stack((raw, 1 - raw)).clamp_min(0.01)
        return float(weights[0] / weights.sum())

    cross = (d.x @ u).prod(1)
    strength = ((d.o * cross * v).mean() / (2 * 1.25**2 * rho * nz)).clamp(0.05, 0.95)
    return Params(u, Law(p, binary(1), binary(2), binary(3), rho, float(strength)))


def setup(seed):
    torch.manual_seed(seed)
    axis = s.unit(seed)
    plain = q.plain(seed + 1000, 64 * 128, axis)
    d, ask, _ = trial(seed + 2000, 4096, axis)
    return axis, plain, parameters(plain, d, ask)


def nuisance(law):
    p = torch.tensor([law.k, law.g, law.link], dtype=D)
    prior = torch.where(FAULTS > 0, p, 1 - p).prod(-1)
    c, k, g, link = torch.broadcast_tensors(C[:, None], *FAULTS.T)
    return prior, law.rho * mu(c, k, g, link)


def initial(law):
    prior, means = nuisance(law)
    w = probs(law)[:, None] * prior
    n = means[:, :, 0]
    start = torch.stack(
        [w * ((1 + n) / 2) ** j * ((1 - n) / 2) ** (2 - j) for j in range(3)]
    )
    return start, means


def table(law):
    start, m = initial(law)
    factor = (
        1 + m.permute(2, 0, 1)[:, None] * torch.tensor([-1, 1])[:, None, None]
    ) / 2
    one = start[:, None, None] * factor
    two = one[:, :, :, None, None] * factor
    return tuple(t.sum(-1) for t in (start, one, two))


def belief(d, rec, law, redraw=False):
    idx = (d.n > 0).sum(1)
    if redraw:
        prior, m = nuisance(law)
        means = (prior[None, :, None] * m).sum(1)
        w = probs(law) * (1 + d.n[:, :, None] * means[:, 0]).prod(1)
        choices = means.T[rec.actions.clamp_min(0)]
        w = w * (1 + choices * rec.received[..., None]).prod(1)
    else:
        start, m = initial(law)
        u = start[idx]
        choices = m.permute(2, 0, 1)[rec.actions.clamp_min(0)]
        w = (u * (1 + choices * rec.received[..., None, None]).prod(1)).sum(-1)
    return w / w.sum(-1, keepdim=True)


def route(d, law):
    return (d.t.sum(-1) * math.atanh(law.rho)).tanh()


def components(d, p, alpha=None):
    if alpha is None:
        alpha = p.law.strength * d.o[:, None] * C
    left, right = (d.x @ p.axis).split(1, dim=-1)
    a = 1.25 * (1 + alpha)
    beta = 1.25 * (1 - alpha)
    c = a * (left + right)
    z = beta * (right - left)
    u, v = (-a.square()).exp(), (-beta.square()).exp()
    density = u * c.cosh() + v * z.cosh()
    num = u * c.sinh() + route(d, p.law)[:, None] * v * z.sinh()
    return density, num


def marginal(comp, w):
    density, num = comp
    return (1 + (num * w).sum(-1) / (density * w).sum(-1)) / 2


def direct(d, p, w):
    # Independent twelve-hypothesis enumeration in projected coordinates.
    means = 1.25 * (
        q.SIGNS[None, None]
        + p.law.strength * (d.o[:, None] * C)[..., None, None] * q.SIGNS.flip(-1)
    )
    logit = -0.5 * ((d.x @ p.axis)[:, None, None, :] - means).square().sum(-1)
    post = (logit + w.log()[..., None]).flatten(1).softmax(-1).view_as(logit).sum(1)
    prob = post @ ((q.SIGNS + 1) / 2)
    return s.combine(prob[..., None], route(d, p.law)).squeeze(-1)


def choose(mass, stop, value, price, allowed):
    action = torch.full_like(mass, -1, dtype=torch.long)
    best = stop
    for j in allowed:
        net = value[..., j] - price * PRICE[j] * mass
        take = net > best + TOL * mass
        best = torch.where(take, net, best)
        action = torch.where(take, j, action)
    return best, action


def plan(d, comp, tab, price, allowed=range(5), early=True):
    i = (d.n > 0).sum(1)
    density, num = comp
    prior = tab[0][i]
    gap = ((prior * num.abs()).sum(-1) - (prior * num).sum(-1).abs()) / 2
    done = gap <= min(float(PRICE[j]) for j in allowed) * price * (prior * density).sum(
        -1
    )
    rows = torch.where(~done)[0] if early else torch.arange(len(i))
    actions = torch.full((len(i), 3), -1, dtype=torch.long)
    if len(rows):

        def score(depth):
            weights = tab[depth][i[rows]]
            shape = (len(rows),) + (1,) * (2 * depth) + (3,)
            mass = (weights * density[rows].reshape(shape)).sum(-1)
            sign = (weights * num[rows].reshape(shape)).sum(-1)
            return mass, (mass + sign.abs()) / 2

        m0, v0 = score(0)
        m1, v1 = score(1)
        _, v2 = score(2)
        best, nxt = choose(m1, v1, v2.sum(-1), price, allowed)
        _, first = choose(m0, v0, best.sum(-1), price, allowed)
        actions[rows, 0] = first
        actions[rows, 1:] = torch.where(
            first[:, None] >= 0, nxt[torch.arange(len(rows)), first.clamp_min(0)], -1
        )
    return actions, int(done.sum())


def collect(ask, actions):
    a = actions[:, 0]
    x = ask(a, torch.zeros_like(a))
    j = actions[torch.arange(len(a)), 1 + (x > 0).long()]
    y = ask(j, (a == j).long())
    return Log(torch.stack((a, j), -1), torch.stack((x, y), -1))


def acquire(d, ask, p, price, allowed=range(5)):
    comp = components(d, p)
    tab = table(p.law)
    actions, skip = plan(d, comp, tab, price, allowed)
    brute, _ = plan(d, comp, tab, price, allowed, False)
    assert torch.equal(brute, actions)
    return collect(ask, actions), comp, skip


def verify(d, p, log, comp):
    w = belief(d, log, p.law)
    pr = marginal(comp, w)
    alt = direct(d, p, w)
    error = float((pr - alt).abs().max())
    assert error < 1e-9 and torch.equal(pr > 0.5, alt > 0.5)
    return pr, w, error


def controls(d, p, w, log, comp):
    results = {}
    for k, alpha in (
        ("zero", torch.zeros_like(d.o)),
        ("mean", p.law.strength * d.o * (probs(p.law) @ C)),
        ("single", p.law.strength * d.o * (w @ C)),
    ):
        a, z = components(d, p, alpha[:, None])
        results[k] = ((1 + z / a) / 2).flatten()
    results["redrawn"] = marginal(comp, belief(d, log, p.law, True))
    results["undensity"] = (1 + (w * (comp[1] / comp[0])).sum(1)) / 2
    return results


def policy(d, ask, truth, p, price, name):
    if name == "skip":
        rec = collect(ask, torch.full((len(d.x), 3), -1, dtype=torch.long))
        comp = components(d, p)
        skip = 0
    else:
        rec, comp, skip = acquire(
            d, ask, p, price, [4] if name == "only_v" else range(5)
        )
    pr, w, error = verify(d, p, rec, comp)
    cost = torch.where(rec.actions >= 0, PRICE[rec.actions], 0.0).sum(1) * price
    ok = (pr > 0.5) == truth.y.bool()
    net = ok.double() - cost
    totals = {
        "hits": int(ok.sum()),
        "pairs": int(ok.view(-1, 2).all(-1).sum()),
        "net": float(net.sum()),
        "price": float(cost.sum()),
        "bound": skip,
        "max_error": error,
        "events": {t: int((rec.actions == j).sum()) for j, t in enumerate(KINDS)},
    }
    return totals, net.view(-1, 2).sum(-1), pr, w, rec, comp


def evaluation(d, ask, t, p, known, price):
    main, net, pr, w, rec, comp = policy(d, ask, t, p, price, "all")
    score = {"all": main}
    alt = controls(d, p, w, rec, comp)
    alt["all"] = pr
    for k in ("only_v", "skip", "known"):
        row, z, pred, _, _, _ = policy(
            d, ask, t, known if k == "known" else p, price, k
        )
        score[k] = {**row, "best": float((net - z).max())}
        alt[k] = pred
    pred = {k: v.view(-1, 2) for k, v in alt.items()}
    grade = s.grade(pred, {}, t.y.view(-1, 2), main["max_error"], "all")
    return {**grade, "score": score}


def wiring(seed):
    axis, _, p = setup(seed)
    rows = {}
    for j, (k, law) in enumerate(LAWS.items()):
        d, ask, t = trial(seed + 20000 + j * 1000, 2048, axis, law)
        for denom in (64, 256):
            rows[k + str(denom)] = evaluation(
                d, ask, t, p, Params(axis, law), 1 / denom
            )
    return {
        "seed": seed,
        "params": p.law._asdict(),
        "axis_cos": float(axis @ p.axis),
        "rows": rows,
    }


def summary(rows):
    result = s.summary(rows, "all")
    totals = b.total([r["score"] for r in rows])
    for k in ("only_v", "skip", "known"):
        diff = [r["score"]["all"]["net"] - r["score"][k]["net"] for r in rows]
        current = totals[k]
        current["best"] = max(r["score"][k]["best"] for r in rows)
        current["gain"] = sum(diff)
        current["leave_wire"] = sum(diff) - max(diff)
        current["leave_pair"] = sum(diff) - current["best"]
        current["wins"] = sum(a > 0 for a in diff)
    paid = all(
        totals[k][m] > 0
        for k in ("only_v", "skip")
        for m in ("leave_wire", "leave_pair")
    )
    exact = {
        k: s.robust(result, k)
        for k in ("zero", "mean", "single", "redrawn", "undensity")
    }
    return {
        **result,
        "score": totals,
        "paid": paid,
        "exact": exact,
        "dominates": all(exact.values()),
    }


def study(seeds=SEEDS):
    wires = [wiring(i) for i in seeds]
    return {
        "wires": wires,
        "test": {k: summary([w["rows"][k] for w in wires]) for k in wires[0]["rows"]},
    }


if __name__ == "__main__":
    print(json.dumps(study(), sort_keys=True, separators=(",", ":")))
