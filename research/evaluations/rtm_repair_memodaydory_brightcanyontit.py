"""A relation-conditioned rank-one update inside a four-unit recurrent core."""

import json

import numpy as np
import torch
from rtm_repair_memodaydory_cobaltglentern import breakdown
from rtm_repair_memodaydory_eveningcoastlark import Exact
from rtm_repair_memodaydory_goldcliffchat import Blend
from rtm_repair_memodaydory_goldcliffchat import mixture_loss as baseline
from rtm_repair_memodaydory_quietbirchhawk import dataset
from rtm_repair_memodaydory_wheatarchgull import development, width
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
    votes,
    x,
)

SEEDS = range(313301001, 313301009)


def objective(data, w, mode, trace=None):
    if mode in ("adjust", "external"):
        return baseline(data, w, mode)
    p, e, _, obs, masks, tabs, _, _, target = data
    prior = p.new_tensor(MASS)[None, :, None, None, None]
    state = p[:, None] * prior
    h = p.new_zeros((len(p), 4))
    U = w[3:19].view(4, 4)
    W = w[19:35].view(4, 4)
    u, v, o = w[35:39], w[39:43], w[43:]
    strength, lag = 0.8 * w[:2].sigmoid()
    errors = []
    for t in range(20):
        mass = state * obs[:, t, None]
        norm = mass.sum((1, 2, 3, 4))
        post = mass / norm[:, None, None, None, None]
        y = answers(post.sum(1), masks[:, t], tabs[:, t])
        errors.append((y - target[:, t]).square().sum(1).mean())
        now = post.sum((2, 3, 4))
        before = state.sum((2, 3, 4))
        features = torch.stack(
            [
                torch.ones_like(norm),
                2 * norm - 1,
                now.square().sum(1),
                (now - before).abs().sum(1),
            ],
            1,
        )
        den = post.sum(-1)
        weights = den.sum(1)
        mean = post[..., 1].sum(1) / weights.clamp_min(1e-100)
        delta = post[..., 1] / den.clamp_min(1e-100) - mean[:, None]
        R = 4 * (den * delta.square()).sum((1, 2, 3))
        if mode == "uncertainty":
            R = 4 * (weights * mean * (1 - mean)).sum((1, 2))
        anchor = features @ U + h @ W
        update = ((h @ u) * R)[:, None] * v
        if mode == "addition":
            update = R[:, None] * u + R.square()[:, None] * v
        readout = (anchor + update).tanh()
        h = anchor.tanh() if mode == "late" else readout
        fade = 0.5 * (w[2] + readout @ o).sigmoid()[:, None, None, None, None]
        z = (1 - fade) * post + fade * post.sum(1, keepdim=True) * prior
        z = 0.9 * z + 0.05 * (z[:, :, :, GROUP[1]] + z[:, :, :, GROUP[2]])
        signs = e[:, t + 2 : t + 5, 40].flip(-1)
        fixed = (
            strength * p.new_tensor(SIDES)[None, :, None] * p.new_tensor([1.0, -1.0])
        )
        delayed = lag * torch.cat((signs, -signs), 1)
        rho = 0.16 + torch.cat(
            (fixed.expand(len(p), 3, 2), delayed[:, :, None].expand(-1, -1, 2)), 1
        )
        base = ((1 - rho) * 0.5)[:, :, :, None, None]
        state = (1 - base) * z + base * z.flip(-1)
        if trace is not None:
            trace.append(
                (
                    y[0].detach().numpy(),
                    state[0].detach().numpy(),
                    h[0].detach().numpy(),
                )
            )
    return torch.stack(errors).mean()


@torch.enable_grad()
def train(first, coef, n=8, assign=schedule):
    data = samples(first, coef, n, assign)
    models = {}
    curves = {}
    for key in ("memory", "addition", "late", "uncertainty", "adjust", "external"):
        z = torch.zeros(7 if key in ("adjust", "external") else 47, dtype=torch.float64)
        if len(z) == 47:
            z[3:] = 0.2 * torch.sin(torch.arange(1, 45, dtype=torch.float64))
        z.requires_grad_()
        opt = torch.optim.Adam([z], lr=0.1)
        curves[key] = []
        for _ in range(8):
            opt.zero_grad()
            loss = objective(data, z, key)
            curves[key].append(loss.item())
            loss.backward()
            opt.step()
        models[key] = z.detach().numpy().copy()
    return models, curves


class Full:
    def __init__(self, p, ar, w, mode="memory"):
        self.p = MASS[:, None, None, None] * p
        self.h = np.zeros(4)
        self.w = w
        self.scale, self.lag, self.fade = params(w[:3])
        self.hist = [2 * int(r[2]) - 1 for r in ar]
        self.mode = mode

    def see(self, row, mask, pack):
        obs = d.like(row, mask)[None]
        z = self.p * obs
        norm = z.sum()
        z = z / norm
        y = read(z.sum(0), mask, pack)
        w = z.sum((1, 2, 3))
        f = np.array([1.0, 2 * norm - 1, w @ w, abs(w - self.p.sum((1, 2, 3))).sum()])
        den = z.sum(-1)
        mean = z[..., 1].sum(0) / np.maximum(den.sum(0), 1e-100)
        diff = z[..., 1] / np.maximum(den, 1e-100) - mean
        rel = 4 * np.sum(den * diff**2)
        if self.mode == "uncertainty":
            rel = 4 * np.sum(den.sum(0) * mean * (1 - mean))
        vec = self.w
        q0 = vec[3:19].reshape(4, 4)
        mat = vec[19:35].reshape(4, 4)
        u, v, o = vec[35:39], vec[39:43], vec[43:]
        anchor = f @ q0 + self.h @ mat
        if self.mode == "addition":
            view = np.tanh(anchor + rel * u + rel**2 * v)
        else:
            view = np.tanh(f @ q0 + self.h @ (mat + rel * np.outer(u, v)))
        self.h = np.tanh(anchor) if self.mode == "late" else view
        self.fade = 0.5 / (1 + np.exp(-vec[2] - view @ o))
        kernel = (1 - self.fade) * np.eye(9) + self.fade * MASS[:, None]
        u = np.einsum("ij,jhgm->ihgm", kernel, z)
        v = 0.9 * u + 0.05 * (u[:, :, GROUP[1]] + u[:, :, GROUP[2]])
        self.hist.append(2 * int(row[6]) - 1)
        base = np.array(
            [[0.42 - 0.5 * self.scale * s, 0.42 + 0.5 * self.scale * s] for s in SIDES]
            + [
                [0.42 - 0.5 * self.lag * i * self.hist[-1 - j]] * 2
                for i in (1, -1)
                for j in range(3)
            ]
        )[:, :, None, None]
        self.p = (1 - base) * v + base * v[..., ::-1]
        return y


class Signed:
    def __init__(self, p, ar, w, polarity=1.0):
        self.h = np.zeros(4)
        self.polarity = polarity
        self.mass = MASS[:, None, None] * p.sum(-1)
        self.bias = MASS[:, None, None] * (p[..., 0] - p[..., 1])
        self.scale, self.lag, self.fade = params(w[:3])
        self.w = w
        self.last = [2 * int(r[2]) - 1 for r in ar[-2:]]

    def distribution(self):
        return np.stack([self.mass + self.bias, self.mass - self.bias], -1) * 0.5

    def see(self, row, mask, pack):
        like = d.like(row, mask)
        avg = like.mean(-1)
        side = 0.5 * (like[..., 0] - like[..., 1])
        mass = avg * self.mass + side * self.bias
        bias = side * self.mass + avg * self.bias
        self.evidence = mass.sum()
        mass /= self.evidence
        bias /= self.evidence
        a, b = mass.sum(0), bias.sum(0)
        y = read(0.5 * np.stack([a + b, a - b], -1), mask, pack)
        now = mass.sum((1, 2))
        self.belief = groups(now)
        inputs = np.array(
            [
                1.0,
                2 * self.evidence - 1,
                now @ now,
                abs(now - self.mass.sum((1, 2))).sum(),
            ]
        )
        signed = b / np.maximum(a, 1e-100) - bias / np.maximum(mass, 1e-100)
        rel = float((mass * signed**2).sum())
        self.relation = rel
        assert 0 <= rel <= 1 + 1e-10
        w = self.w
        h = self.h
        base = inputs @ w[3:19].reshape(4, 4) + h @ w[19:35].reshape(4, 4)
        self.h = np.tanh(base + self.polarity * rel * (h @ w[35:39]) * w[39:43])
        self.fade = 0.25 * (1 + np.tanh(0.5 * (w[2] + self.h @ w[43:])))

        def diffuse(u):
            v = 0.9 * u + 0.05 * (u[:, :, GROUP[1]] + u[:, :, GROUP[2]])
            return (1 - self.fade) * v + self.fade * MASS[:, None, None] * v.sum(0)

        self.mass = diffuse(mass)
        self.last = self.last[-2:] + [2 * int(row[6]) - 1]
        signs = np.array(self.last[::-1])
        rho = 0.16 + np.vstack(
            (
                self.scale * SIDES[:, None] * [1.0, -1.0],
                np.repeat(self.lag * np.r_[signs, -signs][:, None], 2, axis=1),
            )
        )
        self.bias = diffuse(bias) * rho[:, :, None]
        assert (
            abs(self.mass.sum() - 1) < 1e-10
            and np.max(abs(self.bias) - self.mass) < 1e-10
        )
        return y

    def snap(self, y):
        return (
            self.mass.tobytes(),
            y.tobytes(),
            self.bias.tobytes(),
            tuple(self.last),
            self.belief.tobytes(),
            self.h.tobytes(),
            self.fade,
            self.relation,
            float(self.evidence),
        )


def replay(ar, coef, models, certain, entries):
    b = Signed(initial(ar, coef, certain), ar, models["memory"])
    return [b.snap(b.see(*e[:3])) for e in entries]


@torch.enable_grad()
def audit(p, ar, entries, models):
    data = dataset(p, ar, entries)
    error = 0.0

    def numpy_loss(w, mode="memory"):
        obj = Full(p, ar, w, mode)
        ys = [obj.see(*e[:3]) for e in entries]
        return np.square(ys - data[-1][0].numpy()).sum(1).mean()

    for key in ("addition", "late", "uncertainty", "memory"):
        w = models[key]
        z = torch.tensor(w, requires_grad=True)
        trace = []
        loss = objective(data, z, key, trace)
        obj = Full(p, ar, w, key)
        for entry, (y, state, hidden) in zip(entries, trace, strict=True):
            pred = obj.see(*entry[:3])
            error = max(
                error,
                abs(y - entry[3][key]).max(),
                abs(y - pred).max(),
                abs(obj.p - state).max(),
                abs(obj.h - hidden).max(),
            )
        error = max(error, abs(loss.item() - numpy_loss(w, key)))
    grad = torch.autograd.grad(loss, z)[0].numpy()
    directions = np.sin(np.outer(np.arange(1, 4), np.arange(1, 48)))
    directions /= np.linalg.norm(directions, axis=1, keepdims=True)
    numeric = np.array(
        [(numpy_loss(w + h) - numpy_loss(w - h)) / 2e-5 for h in directions * 1e-5]
    )
    diff = float(abs(directions @ grad - numeric).max())
    assert error < 1e-10 and diff < 1e-6
    return [float(error), diff]


def run(seed, k, kind, interrupt, coef, flips, models, threshold=0.0, assign=schedule):
    pattern = assign(seed, k)
    events = release(seed, k, kind, interrupt, x.truth(seed, k), seed, pattern)
    ar, logs = transfer(events, k % 2, flips)
    p = initial(ar, coef)
    w = models["memory"]
    bank = {
        "memory": Signed(p, ar, w),
        "joint": Exact(p, ar, w, "joint"),
        "cut": Exact(p, ar, w, "cut"),
        "reverse": Signed(p, ar, w, -1.0),
        "off": Signed(p, ar, w, 0.0),
        "addition": Full(p, ar, models["addition"], "addition"),
        "late": Full(p, ar, models["late"], "late"),
        "uncertainty": Full(p, ar, models["uncertainty"], "uncertainty"),
        "adjust": Exact(p, ar, models["adjust"], "adjust"),
        "external": Blend(p, ar, models["external"]),
    }
    near = []
    trace = []
    b = bank["memory"]
    fixed = moments(p)
    ref = Full(p, ar, w)
    entries = []
    prob = []
    error = nll = 0.0
    for event in events:
        pre = prepare(event, x.law(k % 2))
        masks = q.bits(event)
        pred, _ = votes(fixed, masks, pre)
        i = q.rank(pred.max(2).sum(1))
        near.append(width(pred[i]) <= threshold)
        row, known = q.tools.observe(event, pre, i)
        mask = masks[i]
        pack = q.v.packet(row, known, pre[2])
        pred = {tag: g.see(row, mask, pack) for tag, g in bank.items()}
        pred["fixed"], fixed, _, _ = transition(fixed, row, mask, pack)
        pred["direct"] = ref.see(row, mask, pack)
        y = pred["memory"]
        error = max(
            error,
            float(abs(b.h - ref.h).max()),
            float(abs(b.fade - ref.fade)),
            float(abs(ref.p - b.distribution()).max()),
            float(abs(y - pred["direct"]).max()),
        )
        assert error < 1e-10 and q.rank(y) == q.rank(pred["direct"])
        trace.append(
            [
                b.relation,
                b.fade,
                b.fade - bank["off"].fade,
                float(abs(b.h - bank["off"].h).max()),
            ]
        )
        prob.append(b.belief)
        nll -= float(np.log(b.evidence))
        entries.append((row, mask, pack, pred, b.snap(y)))
    out, _rows = score([(logs, entries)], {k: (0, k) for k in entries[0][3]})
    out["strips"] = breakdown(entries, near)
    if k == 0:
        out["numeric"] = audit(p, ar, entries, models)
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
        hidden=trace,
    )
    return out


def study(seeds):
    first = seeds[0]
    fit = m.fit(first + 50000)
    models, curves = train(first + 60000, fit[1])
    threshold = development(first + 70000, fit[1])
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
                threshold,
            )
            for k in range(8)
        ]
        for i in range(8)
    ]
    return {
        "threshold": threshold,
        "version": a.version(),
        "batches": batches,
        "fit": [v.tolist() for v in fit],
        "curves": curves,
        "weights": {k: w.tolist() for k, w in models.items()},
    }


if __name__ == "__main__":
    print(json.dumps(study(SEEDS), sort_keys=True, allow_nan=False))
