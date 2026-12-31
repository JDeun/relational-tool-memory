"""Check every trained recurrent readout on new fixed trajectories."""

import json

import numpy as np
import torch
from rtm_repair_memodaydory_eveningcoastlark import Exact, Mix, replay
from rtm_repair_memodaydory_goldcliffchat import Blend, mixture_loss, train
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
    schedule,
    score,
    transfer,
    transition,
    variant,
    votes,
    x,
)

SEEDS = range(310101001, 310101009)


def trace_loss(data, w, mode, trace):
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
        trace.append(
            [y[0].detach().numpy(), state[0].detach().numpy(), flat[0].detach().numpy()]
        )
    return torch.stack(errors).mean()


def dataset(p, ar, entries):
    e = np.zeros((24, 41))
    e[:, 40] = [2 * int(r[2]) - 1 for r in ar] + [2 * int(v[0][6]) - 1 for v in entries]
    obs = np.stack([d.like(v[0], v[1]) for v in entries])
    masks = np.stack([v[1] for v in entries]).astype(bool)
    tabs = np.stack([v[2][2] for v in entries])
    target = np.eye(4)[[r[0][4].index(r[0][1].checked) for r in entries]]
    return [
        torch.from_numpy(z[None]) for z in (p, e, e, obs, masks, tabs, e, e, target)
    ]


def numpy_loss(p, ar, entries, target, w, tag, reference=None):
    b = Blend(p, ar, w) if tag == "external" else Exact(p, ar, w, tag)
    err = 0.0
    values = []
    for i, entry in enumerate(entries):
        y = b.see(*entry[:3])
        values.append(y)
        if reference is not None:
            ans, full, other = reference[i]
            if tag == "external":
                state = b.right.p
                err = max(err, abs(other - b.left.p).max())
            else:
                state = b.p
            err = max(
                err,
                abs(ans - y).max(),
                abs(y - entry[3][tag]).max(),
                abs(state - full).max(),
            )
    return float(np.mean(np.square(np.asarray(values) - target).sum(1))), float(err)


@torch.enable_grad()
def verify(p, ar, entries, models, derivative):
    data = dataset(p, ar, entries)
    target = data[-1][0].numpy()
    checks = {}
    for tag, w in models.items():
        theta = torch.tensor(w, requires_grad=derivative)
        trace = []
        loss = trace_loss(data, theta.detach(), tag, trace)
        actual = mixture_loss(data, theta, tag)
        measured, err = numpy_loss(p, ar, entries, target, w, tag, trace)
        err = max(err, abs(actual.item() - measured), abs(loss.item() - measured))
        assert err < 1e-10
        diff = []
        if derivative:
            actual.backward()
            grad = theta.grad.numpy()
            for h in (1e-5, 5e-6):
                estimates = []
                for vec in np.eye(len(w)) * h:
                    a, b = [
                        numpy_loss(p, ar, entries, target, w + sign * vec, tag)[0]
                        for sign in (1, -1)
                    ]
                    estimates.append((a - b) / (2 * h))
                diff.append(float(np.max(abs(grad - estimates))))
        checks[tag] = [err, *diff]
    return checks


def run(seed, k, kind, interrupt, coef, flips, models, assign=schedule):
    pattern = assign(seed, k)
    events = release(seed, k, kind, interrupt, x.truth(seed, k), seed, pattern)
    ar, logs = transfer(events, k % 2, flips)
    p = initial(ar, coef)
    bank = {"memory": Mix(p, ar, models["memory"], "memory")}
    for key in ("cut", "joint", "adjust"):
        bank[key] = Exact(p, ar, models[key], key)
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
        trace.append(b.k)
        prob.append(b.belief)
        nll -= float(np.log(b.evidence))
        entries.append((row, mask, pack, pred, b.snap(y)))
    out, _rows = score([(logs, entries)], {k: (0, k) for k in entries[0][3]})
    out["checks"] = verify(p, ar, entries, models, k == 0)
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
