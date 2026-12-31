"""Separate surprise and concentration under the same parameter budget."""

import json

import numpy as np
import torch
from rtm_repair_memodaydory_eveningcoastlark import (
    Exact as Original,
)
from rtm_repair_memodaydory_eveningcoastlark import (
    keep,
    reduce_moments,
)
from rtm_repair_memodaydory_goldcliffchat import Blend
from rtm_repair_memodaydory_goldcliffchat import mixture_loss as baseline
from rtm_repair_memodaydory_quietbirchhawk import dataset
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

SEEDS = range(310501001, 310501009)


def controls(tag, w, prior, post, norm):
    if tag not in ("coupled", "tied"):
        k = 1 / (1 + np.exp(-w[5] - w[6] * (post @ post)))
        fade = 0.5 / (
            1 + np.exp(-w[2] - w[3] * (2 * norm - 1) - w[4] * abs(post - prior).sum())
        )
        return (1.0 if tag == "nokeep" else k), (
            params(w[:3])[2] if tag == "nofade" else fade
        )
    base = params(w[:3])[2]
    k = keep("memory", w, prior, post, norm)
    fade = base * (k if tag == "tied" else 1 - k)
    return (1.0 if tag == "nokeep" else k), (base if tag == "nofade" else fade)


def mixture_loss(data, w, mode):
    if mode not in ("memory", "coupled", "tied"):
        return baseline(data, w, "memory" if mode == "preserve" else mode)
    p, e, _, obs, masks, tabs, _, _, target = data
    prior = p.new_tensor(MASS)[None, :, None, None, None]
    state = p[:, None] * prior
    strength, lag, fade = w[:3].sigmoid() * p.new_tensor([0.8, 0.8, 0.5])

    errors = []
    for t in range(20):
        mass = state * obs[:, t, None]
        post = mass / mass.sum((1, 2, 3, 4), keepdim=True)
        y = answers(post.sum(1), masks[:, t], tabs[:, t])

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
        next_fade = fade * (k if mode == "tied" else 1 - k)
        if mode == "memory":
            k = (w[5] + w[6] * f[:, 2]).sigmoid()[:, None, None, None, None]
            next_fade = (
                0.5
                * (w[2] + w[3] * f[:, 1] + w[4] * f[:, 3]).sigmoid()[
                    :, None, None, None, None
                ]
            )
        errors.append((y - target[:, t]).square().sum(1).mean())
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
        state = ((1 + rho) * z + (1 - rho) * z.flip(-1)) / 2
    return torch.stack(errors).mean()


@torch.enable_grad()
def train(first, coef, n=8, assign=schedule):
    data = samples(first, coef, n, assign)
    models = {}
    curves = {}
    for key, count in (
        ("memory", 7),
        ("tied", 7),
        ("coupled", 7),
        ("preserve", 7),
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
        self.k, self.rate = controls(self.tag, self.weights, a.sum(1), w, self.evidence)
        prior = u[:, [0, 3]].copy()
        u = reduce_moments(u, self.k)
        assert (
            np.max(abs(u.sum(0) - total)) < 1e-10
            and np.max(abs(u[:, [0, 3]] - prior)) < 1e-10
        )
        v = 0.9 * u + 0.05 * (u[:, :, GROUP[1]] + u[:, :, GROUP[2]])
        z = (1 - self.rate) * v + self.rate * MASS[:, None, None] * v.sum(0)
        self.last = self.last[-2:] + [2 * int(row[6]) - 1]
        g = np.array(self.last[::-1])
        off = self.scale * SIDES[:, None]
        left = z[:3, 1].copy()
        right = z[:3, 2].copy()
        factor = 1.0
        z[:3, 1] = (0.16 * left + off * right) / factor
        z[:3, 2] = (0.16 * right + off * left) / factor
        z[3:, 1:3] *= ((0.16 + self.lag * np.r_[g, -g]) / factor)[:, None, None]
        self.v = z
        return y

    def snap(self, y):
        return (
            self.v.tobytes(),
            y.tobytes(),
            tuple(self.last),
            self.belief.tobytes(),
            self.k,
            self.rate,
        )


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
        self.k, fade = controls(
            self.tag,
            self.weights,
            self.p.sum((1, 2, 3)),
            z.sum((1, 2, 3)),
            (self.p * d.like(row, mask)[None]).sum(),
        )
        self.rate = fade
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
    for key in ("cut", "joint", "adjust", "preserve"):
        bank[key] = Original(p, ar, models[key], key)
    bank["coupled"] = Exact(p, ar, models["coupled"], "coupled")
    bank["tied"] = Exact(p, ar, models["tied"], "tied")
    for tag in ("nofade", "nokeep"):
        bank[tag] = Exact(p, ar, models["memory"], tag)
    bank["external"] = Blend(p, ar, models["external"])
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
        assert abs(b.k - ref.k) < 1e-10
        assert (
            ref.p.min() >= -1e-12
            and abs(ref.p.sum() - 1) < 1e-10
            and abs(b.rate - ref.rate) < 1e-10
        )
        trace.append([b.k, b.rate])
        prob.append(b.belief)
        nll -= float(np.log(b.evidence))
        entries.append((row, mask, pack, pred, b.snap(y)))
    out, _rows = score([(logs, entries)], {k: (0, k) for k in entries[0][3]})
    labels = pattern[3:23]
    data = dataset(p, ar, entries)
    target = data[-1].numpy()[0]
    check = {}
    for mode, w in models.items():
        y = np.stack([r[3][mode] for r in entries])
        check[mode] = abs(
            float(((y - target) ** 2).sum(1).mean())
            - mixture_loss(data, torch.from_numpy(w), mode).item()
        )
    assert max(check.values()) < 1e-10
    out["alignment"] = max(check.values())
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
