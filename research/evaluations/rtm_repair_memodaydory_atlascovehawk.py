"""Locate attenuation with gradients, one-update removal and exact response sensitivity."""

import itertools
import json
from copy import copy

import numpy as np
import torch
from rtm_repair_memodaydory_brightcanyontit import Full, Signed, audit, replay
from rtm_repair_memodaydory_cobaltglentern import breakdown
from rtm_repair_memodaydory_eveningcoastlark import Exact
from rtm_repair_memodaydory_goldcliffchat import Blend
from rtm_repair_memodaydory_goldcliffchat import mixture_loss as baseline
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
    initial,
    m,
    moments,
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

SEEDS = range(314101001, 314101009)


def objective(data, w, mode, taps):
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
        if mode == "memory" and not y.requires_grad:
            y.requires_grad_(True)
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
        if mode == "memory" and not R.requires_grad:
            R.requires_grad_(True)
        anchor = features @ U + h @ W
        projection = h @ u
        update = (projection * R)[:, None] * v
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
        if mode == "memory":
            taps.append([R, projection, v, update, h, fade, y])
            for value in taps[-1]:
                value.retain_grad()
    return torch.stack(errors).mean()


@torch.enable_grad()
def train(first, coef, n=8, assign=schedule):
    data = samples(first, coef, n, assign)
    models = {}
    curves = {"path": []}
    for key in ("memory", "addition", "late", "uncertainty", "adjust", "external"):
        z = torch.zeros(7 if key in ("adjust", "external") else 47, dtype=torch.float64)
        if len(z) == 47:
            z[3:] = 0.2 * torch.sin(torch.arange(1, 45, dtype=torch.float64))
        z.requires_grad_()
        opt = torch.optim.Adam([z], lr=0.1)
        curves[key] = []
        for _ in range(8):
            opt.zero_grad()
            taps = []
            loss = objective(data, z, key, taps)
            curves[key].append(loss.item())
            loss.backward()
            if taps:
                curves["path"].append(
                    [
                        [
                            [
                                float(t.detach().abs().mean()),
                                0.0 if t.grad is None else float(t.grad.abs().mean()),
                            ]
                            for t in row
                        ]
                        for row in taps
                    ]
                )
            opt.step()
        models[key] = z.detach().numpy().copy()
    return models, curves


def endpoints(before, row, mask, next_row, next_mask, pack):
    w = before.w
    post = before.distribution() * d.like(row, mask)[None]
    Z = post.sum()
    post /= Z
    pj = post.sum((1, 2, 3))
    f = np.array([1.0, 2 * Z - 1, pj @ pj, abs(pj - before.mass.sum((1, 2))).sum()])
    anchor = f @ w[3:19].reshape(4, 4) + before.h @ w[19:35].reshape(4, 4)
    den = post.sum(-1)
    mean = post[..., 1].sum(0) / np.maximum(den.sum(0), 1e-100)
    r = 4 * (den * (post[..., 1] / np.maximum(den, 1e-100) - mean) ** 2).sum()
    bump = r * (before.h @ w[35:39]) * w[39:43]
    ids = before.last[-2:] + [2 * int(row[6]) - 1]
    signs = np.array(ids[::-1])
    rho = 0.16 + np.vstack(
        [
            before.scale * SIDES[:, None] * [1.0, -1.0],
            np.repeat(before.lag * np.r_[signs, -signs][:, None], 2, axis=1),
        ]
    )
    flip = ((1 - rho) / 2)[:, :, None, None]

    def numerator(x):
        y = 0.9 * x + 0.05 * (x[:, :, GROUP[1]] + x[:, :, GROUP[2]])
        z = ((1 - flip) * y + flip * y[..., ::-1]).sum(0) * d.like(next_row, next_mask)
        norm = z.sum()
        assert norm > 0.0
        return read(z / norm, next_mask, pack) * norm, norm

    n0, z0 = numerator(post)
    n1, z1 = numerator(MASS[:, None, None, None] * post.sum(0))

    def value(t):
        h = np.tanh(anchor + t * bump)
        fade = 0.5 / (1 + np.exp(-w[2] - h @ w[43:]))
        rate = fade * (1 - 2 * fade) * (((1 - h * h) * bump) @ w[43:])
        den = (1 - fade) * z0 + fade * z1
        return ((1 - fade) * n0 + fade * n1) / den, den, fade, rate

    y, d1, f1, rate = value(1.0)
    q0, d0, f0, _ = value(0.0)
    cross = n1 * z0 - n0 * z1
    delta = (f1 - f0) * cross / (d1 * d0)
    deriv = rate * cross / (d1**2)
    check = (value(1 + 1e-5)[0] - value(1 - 1e-5)[0]) / 2e-5
    return y, q0, delta, deriv, check


def pulse(p, ar, w, entries):
    b = Signed(p, ar, w)
    rows = []
    for e, n in itertools.pairwise(entries):
        base, alt, delta, deriv, diff = endpoints(b, e[0], e[1], *n[:3])
        off = copy(b)
        off.polarity = 0.0
        other = off.see(*e[:3])
        y = b.see(*e[:3])
        assert np.array_equal(y, other)
        remove = off.see(*n[:3])
        pred = n[3]["memory"]
        err = max(
            abs(pred - base).max(),
            abs(remove - alt).max(),
            abs(pred - remove - delta).max(),
        )
        slope = abs(deriv - diff).max()
        assert err < 1e-10 and slope < 1e-6
        single = abs(pred - remove).max()
        full = abs(pred - n[3]["off"]).max()
        gap = np.diff(np.sort(pred)[-2:])[0]
        safe = gap > 2 * single + 1e-12
        changed = q.rank(remove) != q.rank(pred)
        assert not (safe and changed)
        rows.append(
            [
                float(v)
                for v in (
                    single,
                    full,
                    abs(deriv).max(),
                    err,
                    slope,
                    safe,
                    changed,
                    q.rank(pred) != q.rank(n[3]["off"]),
                )
            ]
        )
    return rows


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
    out["pulse"] = pulse(p, ar, w, entries)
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
