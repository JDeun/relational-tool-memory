"""Test if a scalar output mixture can reproduce an internal trajectory."""

import json

import numpy as np
import torch
from rtm_repair_memodaydory_eveningcoastlark import Exact, Mix, keep, replay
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
    initial,
    m,
    moments,
    prepare,
    q,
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

SEEDS = range(309101001, 309101009)


def distance(y, left, right):
    v = right - left
    n = v @ v
    t = 0.0 if n == 0 else np.clip((y - left) @ v / n, 0.0, 1.0)
    return float(np.linalg.norm(y - left - t * v))


class Blend:
    def __init__(self, p, ar, w):
        self.left = Exact(p, ar, w, "cut")
        self.right = Exact(p, ar, w, "joint")
        self.w = w

    def see(self, row, mask, pack):
        mass = self.right.p * d.like(row, mask)[None]
        k = keep(
            "memory",
            self.w,
            self.right.p.sum((1, 2, 3)),
            mass.sum((1, 2, 3)) / mass.sum(),
            mass.sum(),
        )
        return (1 - k) * self.left.see(row, mask, pack) + k * self.right.see(
            row, mask, pack
        )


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
        if mode in ("memory", "adjust", "external"):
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
        if mode in ("cut", "memory"):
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


def run(seed, k, kind, interrupt, coef, flips, models, assign=schedule):
    pattern = assign(seed, k)
    events = release(seed, k, kind, interrupt, x.truth(seed, k), seed, pattern)
    ar, logs = transfer(events, k % 2, flips)
    p = initial(ar, coef)
    bank = {"memory": Mix(p, ar, models["memory"], "memory")}
    for key in ("cut", "joint", "adjust"):
        bank[key] = Exact(p, ar, models[key], key)
    bank["external"] = Blend(p, ar, models["external"])
    bank["zero"] = Exact(p, ar, models["memory"], "cut")
    bank["one"] = Exact(p, ar, models["memory"], "joint")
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
        assert abs(b.k - ref.k) < 1e-10
        distances.append(distance(y, pred["zero"], pred["one"]))
        trace.append(b.k)
        prob.append(b.belief)
        nll -= float(np.log(b.evidence))
        entries.append((row, mask, pack, pred, b.snap(y)))
    out, _rows = score([(logs, entries)], {k: (0, k) for k in entries[0][3]})
    assert max(distances[:2]) < 1e-10
    out["distance"] = distances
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
