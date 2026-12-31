"""Condition the retention rule on the interpretation and partition."""

import json

import numpy as np
import torch
from rtm_repair_memodaydory_eveningcoastlark import Exact as Endpoint
from rtm_repair_memodaydory_eveningcoastlark import reduce_moments
from rtm_repair_memodaydory_goldcliffchat import Blend, distance
from rtm_repair_memodaydory_neworchardowl import possible
from rtm_repair_memodaydory_willowcoastrobin import (
    GROUP,
    MASS,
    SIDES,
    a,
    answers,
    classify,
    d,
    damage,
    evaluate,
    groups,
    initial,
    m,
    moments,
    params,
    prepare,
    q,
    read,
    release,
    samples,
    schedule,
    score,
    transfer,
    transition,
    variant,
    visible,
    votes,
    x,
)

SEEDS = range(309501001, 309501009)


def local(prior, mass, w):
    a = prior.sum(0)
    b = mass.sum(0)
    valid = (a > 1e-9) & (b > 1e-9)
    denom = np.where(valid, a, 1.0)
    old = prior / denom
    new = mass / np.where(valid, b, 1.0)
    f = np.stack(
        [np.ones_like(a), 2 * b / denom - 1, (new * new).sum(0), abs(new - old).sum(0)],
        -1,
    )
    return np.where(valid, 1 / (1 + np.exp(-(f @ w[3:]))), 0.5)


def mixture_loss(data, w, mode):
    p, e, _, obs, masks, tabs, _, _, target = data
    prior = p.new_tensor(MASS)[None, :, None, None, None]
    state = p[:, None] * prior
    strength, lag, fade = w[:3].sigmoid() * p.new_tensor([0.8, 0.8, 0.5])
    flat = state
    errors = []
    for t in range(20):
        mass = state * obs[:, t, None]
        post = mass / mass.sum((1, 2, 3, 4), keepdim=True)
        y = answers(post.sum(1), masks[:, t], tabs[:, t])

        next_fade = fade
        if mode in ("globalgate", "adjust", "external"):
            norm = mass.sum((1, 2, 3, 4))
            now = post.sum((2, 3, 4))
            old = state.sum((2, 3, 4))
            f = torch.stack(
                [
                    torch.ones_like(norm),
                    2 * norm - 1,
                    now.square().sum(1),
                    (now - old).abs().sum(1),
                ],
                1,
            )
            k = (f @ w[3:]).sigmoid()[:, None, None, None, None]
            if mode == "adjust":
                next_fade = fade * k
        if mode == "external":
            alt = flat * obs[:, t, None]
            alt = alt / alt.sum((1, 2, 3, 4), keepdim=True)
            other = answers(alt.sum(1), masks[:, t], tabs[:, t])
            y = other + k.reshape(-1, 1) * (y - other)
            left = alt.sum(-1, keepdim=True)
            total = left.sum(1, keepdim=True)
            center = (
                left
                * alt.sum(1, keepdim=True)
                / torch.where(total > 0, total, torch.ones_like(total))
            )
            u = (1 - fade) * center + fade * center.sum(1, keepdim=True) * prior
            v = 0.9 * u + 0.05 * (u[:, :, :, GROUP[1]] + u[:, :, :, GROUP[2]])
        errors.append((y - target[:, t]).square().sum(1).mean())
        if mode == "memory":
            before = state.sum(-1)
            after = mass.sum(-1)
            a = before.sum(1)
            b = after.sum(1)
            valid = (a > 1e-9) & (b > 1e-9)
            denom = torch.where(valid, a, torch.ones_like(a))
            old = before / denom[:, None]
            now = after / torch.where(valid, b, torch.ones_like(b))[:, None]
            f = torch.stack(
                [
                    torch.ones_like(a),
                    2 * b / denom - 1,
                    now.square().sum(1),
                    (now - old).abs().sum(1),
                ],
                -1,
            )
            k = torch.where(valid, (f @ w[3:]).sigmoid(), 0.5)[:, None, :, :, None]
        if mode in ("cut", "memory", "globalgate"):
            if mode == "cut":
                k = 0.0
            row = post.sum(-1, keepdim=True)
            den = row.sum(1, keepdim=True)
            approx = (
                row
                * post.sum(1, keepdim=True)
                / torch.where(den > 0, den, torch.ones_like(den))
            )
            post = k * post + (1 - k) * approx
        z = (1 - next_fade) * post + next_fade * post.sum(1, keepdim=True) * prior
        z = 0.9 * z + 0.05 * (z[:, :, :, GROUP[1]] + z[:, :, :, GROUP[2]])
        signs = e[:, t + 2 : t + 5, 40].flip(-1)
        direct = (
            strength * p.new_tensor(SIDES)[None, :, None] * p.new_tensor([1.0, -1.0])
        )
        delayed = lag * torch.cat((signs, -signs), 1)
        rho = (
            0.16
            + torch.cat(
                (direct.expand(len(p), 3, 2), delayed[:, :, None].expand(-1, -1, 2)), 1
            )[:, :, :, None, None]
        )
        if mode == "external":
            flat = ((1 + rho) * v + (1 - rho) * v.flip(-1)) / 2
        state = ((1 + rho) * z + (1 - rho) * z.flip(-1)) / 2
    return torch.stack(errors).mean()


@torch.enable_grad()
def train(first, coef, n=8, assign=schedule):
    data = samples(first, coef, n, assign)
    models = {}
    curves = {}
    for key, count in (
        ("memory", 7),
        ("globalgate", 7),
        ("external", 7),
        ("adjust", 7),
        ("cut", 3),
        ("joint", 3),
    ):
        z = torch.zeros(count, dtype=torch.float64, requires_grad=True)
        opt = torch.optim.Adam([z], lr=0.1)
        curves[key] = []
        for _ in range(8):
            opt.zero_grad()
            loss = mixture_loss(data, z, key)
            curves[key].append(loss.item())
            loss.backward()
            opt.step()
        models[key] = z.detach().numpy().copy()
    return models, curves


class Mix:
    def __init__(self, p, ar, w, tag):
        self.v = MASS[:, None, None] * moments(p)
        self.scale, self.lag, self.fade = params(w[:3])
        self.weights = w
        self.tag = tag
        self.last = [2 * int(u[2]) - 1 for u in ar[-2:]]
        self.anchor = moments(p) if tag == "readout" else None

    def see(self, row, mask, pack):
        a, b, d, c = self.v.transpose(1, 0, 2)
        e, f = row[3].T
        s, t = (e + f) / 2, (e - f) / 2
        mass = s * a + t * np.where(mask, d, b)
        u = (
            np.stack(
                [
                    mass,
                    s * b + t * np.where(mask, c, a),
                    s * d + t * np.where(mask, a, c),
                    s * c + t * np.where(mask, b, d),
                ],
                1,
            )
            / mass.sum()
        )
        total = u.sum(0)
        y = visible(total, mask).ravel() @ pack[2]
        w = u[:, 0].sum(1)
        self.belief = groups(w)
        self.evidence = mass.sum()
        old = np.stack([a + c, a - c], 1) / 2
        obs = np.stack([u[:, 0] + u[:, 3], u[:, 0] - u[:, 3]], 1) * self.evidence / 2
        self.k = local(old, obs, self.weights)
        u = reduce_moments(u, self.k)
        if self.tag == "readout":
            _, self.anchor, _, _ = transition(self.anchor, row, mask, pack)
            total = self.anchor
            v = w[:, None, None] * total
            decay = True
        else:
            if self.tag == "erase":
                u = w[:, None, None] * total
            if self.tag == "reset":
                u = MASS[:, None, None] * total
            v = 0.9 * u + 0.05 * (u[:, :, GROUP[1]] + u[:, :, GROUP[2]])
            decay = False
        z = (1 - self.fade) * v + self.fade * MASS[:, None, None] * v.sum(0)
        self.last = self.last[-2:] + [2 * int(row[6]) - 1]
        g = np.array(self.last[::-1])
        off = self.scale * SIDES[:, None]
        left = z[:3, 1].copy()
        right = z[:3, 2].copy()
        factor = 0.16 if decay else 1.0
        z[:3, 1] = (0.16 * left + off * right) / factor
        z[:3, 2] = (0.16 * right + off * left) / factor
        z[3:, 1:3] *= ((0.16 + self.lag * np.r_[g, -g]) / factor)[:, None, None]
        self.v = z
        return y

    def snap(self, y):
        return (self.v.tobytes(), y.tobytes(), tuple(self.last), self.belief.tobytes())


class Exact:
    def __init__(self, p, ar, w, tag="memory"):
        self.p = MASS[:, None, None, None] * p
        self.scale, self.lag, self.fade = params(w[:3])
        self.tag = tag
        self.weights = w
        self.history = [2 * int(t[2]) - 1 for t in ar]

    def see(self, row, mask, pack):
        z = self.p * d.like(row, mask)[None]
        z /= z.sum()
        y = read(z.sum(0), mask, pack)
        self.belief = groups(z.sum((1, 2, 3)))
        raw = self.p * d.like(row, mask)[None]
        self.k = local(self.p.sum(3), raw.sum(3), self.weights)[..., None]
        fade = self.fade
        if self.tag == "adjust":
            fade *= self.k
        else:
            side = z.sum(3, keepdims=True)
            den = side.sum(0, keepdims=True)
            center = side * z.sum(0, keepdims=True) / np.where(den > 0, den, 1.0)
            z = self.k * z + (1 - self.k) * center
        step = np.eye(9) * (1 - fade) + fade * MASS[:, None]
        u = np.einsum("ij,jhgm->ihgm", step, z)
        v = 0.9 * u + 0.05 * (u[:, :, GROUP[1]] + u[:, :, GROUP[2]])
        self.history.append(2 * int(row[6]) - 1)
        f = np.array(
            [[0.42 - 0.5 * self.scale * s, 0.42 + 0.5 * self.scale * s] for s in SIDES]
            + [
                [0.42 - 0.5 * self.lag * i * self.history[-1 - j]] * 2
                for i in (1, -1)
                for j in range(3)
            ]
        )[:, :, None, None]
        self.p = (1 - f) * v + f * v[..., ::-1]
        return y


def replay(ar, coef, models, certain, entries):
    b = Mix(initial(ar, coef, certain), ar, models["memory"], "memory")
    return [b.snap(b.see(*e[:3])) for e in entries]


def run(seed, k, kind, interrupt, coef, flips, models, assign=schedule):
    pattern = assign(seed, k)
    events = release(seed, k, kind, interrupt, x.truth(seed, k), seed, pattern)
    ar, logs = transfer(events, k % 2, flips)
    p = initial(ar, coef)
    bank = {"memory": Mix(p, ar, models["memory"], "memory")}
    for key in ("cut", "joint", "adjust"):
        bank[key] = Endpoint(p, ar, models[key], key)
    bank["external"] = Blend(p, ar, models["external"])
    bank["zero"] = Endpoint(p, ar, models["memory"], "cut")
    bank["one"] = Endpoint(p, ar, models["memory"], "joint")
    rare = []
    bank["globalgate"] = Endpoint(p, ar, models["globalgate"])
    spread = []
    distances = []
    trace = []
    b = bank["memory"]
    fixed = moments(p)
    ref = Exact(p, ar, models["memory"])
    entries = []
    prob = []
    error = nll = 0.0
    for event in events:
        pre = prepare(event, x.law(k % 2))
        masks = q.bits(event)
        pred, _ = votes(fixed, masks, pre)
        i = q.rank(pred.max(2).sum(1))
        row, known = q.tools.observe(event, pre, i)
        mask = masks[i]
        pack = q.v.packet(row, known, pre[2])
        pred = {tag: g.see(row, mask, pack) for tag, g in bank.items()}
        pred["fixed"], fixed, _, _ = transition(fixed, row, mask, pack)
        pred["direct"] = ref.see(row, mask, pack)
        y = pred["memory"]
        error = max(
            error,
            float(abs(pred["direct"] - y).max()),
            float(abs(b.v - np.stack([moments(z) for z in ref.p])).max()),
            float(abs(b.belief - ref.belief).max()),
        )
        assert q.rank(y) == q.rank(pred["direct"]) and error < 1e-10
        assert np.max(abs(b.k - ref.k[..., 0]) * ref.p.sum((0, 3))) < 1e-10
        spread.append(float(np.ptp(b.k)))
        rare.append(possible(y, pred["zero"], pred["one"]))
        distances.append(distance(y, pred["zero"], pred["one"]))
        trace.append(float(b.k.mean()))
        prob.append(b.belief)
        nll -= float(np.log(b.evidence))
        entries.append((row, mask, pack, pred, b.snap(y)))
    out, _rows = score([(logs, entries)], {k: (0, k) for k in entries[0][3]})
    assert distances[0] < 1e-10
    out["localspread"] = spread
    out["distance"] = distances
    for name, index in (("different", 0), ("unattainable", 1)):
        selected = [r for r, v in zip(_rows, rare, strict=True) if v[index]]
        out[name] = q.a.summary(selected, tuple(entries[0][3])) if selected else None
    labels = pattern[3:23]
    clean = [(u, y ^ int(f), b) for (u, y, b), f in zip(ar, flips, strict=True)]
    before = [e[4] for e in entries]
    good = replay(clean, coef, models, True, entries)
    assert before == replay(ar, coef, models, False, entries) and good == replay(
        clean, coef, models, True, entries
    )
    changes = sum(
        q.rank(np.frombuffer(u[1])) != q.rank(np.frombuffer(v[1]))
        for u, v in zip(before, good, strict=True)
    )
    out.update(
        kind=kind,
        interrupt=interrupt,
        corrupt=any(flips),
        damage=classify(flips),
        error=error,
        revised=changes,
        mixed=evaluate(prob, labels),
        after_first=evaluate(prob[1:], labels[1:]),
        first_id=evaluate(prob[:1], labels[:1]),
        cause=int(labels[0]),
        nll=nll,
        retain=trace,
    )
    return out


def study(seeds):
    first = seeds[0]
    fit = m.fit(first + 50000)
    models, curves = train(first + 60000, fit[1])
    batches = [
        [
            run(
                first + i,
                k,
                q.u.KINDS[(i + k) % 4],
                (i + k) % 8 >= 4,
                fit[1],
                damage(first + i, k, variant(first, k, i)),
                models,
            )
            for k in range(8)
        ]
        for i in range(8)
    ]
    return {
        "version": a.version(),
        "batches": batches,
        "fit": [v.tolist() for v in fit],
        "curves": curves,
        "weights": {k: w.tolist() for k, w in models.items()},
    }


if __name__ == "__main__":
    print(json.dumps(study(SEEDS), sort_keys=True, allow_nan=False))
