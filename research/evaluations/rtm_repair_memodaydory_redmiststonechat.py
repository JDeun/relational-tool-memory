"""Differentiate through the same projection used during inference."""

import json

import numpy as np
import torch
from rtm_repair_memodaydory_sunwillowhawk import Compact, Exact, Small, replay
from rtm_repair_memodaydory_willowcoastrobin import (
    GROUP,
    MASS,
    SIDES,
    Mix,
    a,
    answers,
    classify,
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

SEEDS = range(307501001, 307501009)


def projected(data, w, key):
    p, e, _, obs, masks, tabs, _, _, target = data
    prior = p.new_tensor(MASS)[None, :, None, None, None]
    state = p[:, None] * prior
    strength, lag, fade = w.sigmoid() * p.new_tensor([0.8, 0.8, 0.5])
    errors = []
    for t in range(20):
        mass = state * obs[:, t, None]
        post = mass / mass.sum((1, 2, 3, 4), keepdim=True)
        y = answers(post.sum(1), masks[:, t], tabs[:, t])
        errors.append((y - target[:, t]).square().sum(1).mean())
        if key != "joint":
            top = post.sum(1, keepdim=True)
            dims = (3,) if key == "memory" else (3, 4)
            norm = top.sum(dims, keepdim=True)
            raw = post.sum(dims, keepdim=True)
            weights = torch.where(
                norm > 0,
                raw / torch.where(norm > 0, norm, torch.ones_like(norm)),
                prior,
            )
            post = weights * top
        z = (1 - fade) * post + fade * post.sum(1, keepdim=True) * prior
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
    for key in ("memory", "joint", "smallown"):
        z = torch.zeros(3, dtype=torch.float64, requires_grad=True)
        opt = torch.optim.Adam([z], lr=0.1)
        curves[key] = []
        for _ in range(8):
            opt.zero_grad()
            loss = projected(data, z, key)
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
    bank = {
        tag: Mix(p, ar, models["memory"], tag)
        for tag in ("memory", "erase", "reset", "readout")
    }
    bank["joint"] = Mix(p, ar, models["joint"], "memory")
    bank["transfer"] = Compact(p, ar, models["joint"])
    bank["smallown"] = Small(p, ar, models["smallown"])
    bank["memory"] = Compact(p, ar, models["memory"])
    bank["small"] = Small(p, ar, models["joint"])
    full = []
    small = []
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
        f = (1 - b.rates())[:, :, None, None] / 2
        expanded = b.w[:, :, None, :] * b.pre
        complete = (1 - f) * expanded + f * expanded[..., ::-1]
        small.append(bank["small"].belief)
        full.append(bank["joint"].belief)
        error = max(
            error,
            float(abs(pred["direct"] - y).max()),
            float(abs(complete - ref.p).max()),
            float(abs(b.belief - ref.belief).max()),
        )
        assert q.rank(y) == q.rank(pred["direct"]) and error < 1e-10
        prob.append(b.belief)
        nll -= float(np.log(b.evidence))
        entries.append((row, mask, pack, pred, b.snap(y)))
    out, _rows = score([(logs, entries)], {k: (0, k) for k in entries[0][3]})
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
        full=evaluate(full, labels),
        small=evaluate(small, labels),
        cause=int(labels[0]),
        nll=nll,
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
