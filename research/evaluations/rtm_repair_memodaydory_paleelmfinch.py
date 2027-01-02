"""Distinguish persistence from waiting for a transition."""

import json

import numpy as np
import rtm_repair_memodaydory_springislewren as m
import torch
from rtm_repair_memodaydory_springislewren import (
    MATCH,
    Frame,
    a,
    b,
    controls,
    d,
    evidence,
    f,
    lut,
    marginal,
    own,
    q,
    read,
    release,
    score,
    training,
    x,
)

SEEDS = range(286701001, 286701009)
ORDER = [0, 0, 1, 1, 2, 3]
PROJ = m.PROJ[ORDER]
BASE = np.array([1 / 8, 1 / 9, 0.42])
LOGIT = np.log(BASE / (1 - BASE))


def initial():
    s = np.zeros((6, 2, 10, 2))
    s[0] = 0.025 / 4
    s[1] = 0.025 * 3 / 4
    return s


def fold(s):
    return np.stack((s[0] + s[1], s[2] + s[3], s[4], s[5]))


def update(s, obs, agree, weights):
    mass = s * obs[:, ORDER]
    norm = mass.sum((1, 2, 3, 4), keepdim=True)
    post = mass / norm

    def current(y):
        return torch.einsum("bcg,cgj->bj", y.sum((2, 4)), PROJ)

    w = current(post)
    feat = torch.stack(
        (
            torch.ones_like(agree),
            w.square().sum(1),
            (current(s) - w).abs().sum(1),
            agree,
        ),
        1,
    )
    rates = torch.sigmoid(s.new_tensor(LOGIT) + feat @ weights)
    u, v, p = [rates[:, i, None, None, None] for i in range(3)]
    hold, wait, done, next_wait, again, back = post.unbind(1)
    moved = torch.stack(
        (
            hold,
            (1 - u) * wait,
            done + u * wait / 3,
            (1 - v) * next_wait + 2 * u * wait / 3,
            again + 0.5 * v * next_wait,
            back + 0.5 * v * next_wait,
        ),
        1,
    )
    nxt = (1 - p[:, None]) * moved + p[:, None] * moved.flip(-1)
    return nxt, norm.flatten(), rates


def transition(s, obs, agree, coef):
    out, _, rates = update(
        torch.from_numpy(s[None]),
        torch.from_numpy(obs[None]),
        torch.tensor([agree], dtype=torch.float64),
        coef,
    )
    return out.numpy()[0], rates.numpy()[0]


def external(s, obs, agree, coef):
    z = s * obs[ORDER]
    w = marginal(fold(z / z.sum())).sum((0, 2))
    feat = np.array([1.0, w @ w, abs(w - marginal(fold(s)).sum((0, 2))).sum(), agree])
    u, v, p = 1 / (1 + np.exp(-LOGIT - feat @ coef.numpy()))
    mat = np.eye(6)
    mat[1] = [0, 1 - u, u / 3, 2 * u / 3, 0, 0]
    mat[3] = [0, 0, 0, 1 - v, v / 2, v / 2]
    return np.einsum("chgm,cj,mt->jhgt", z / z.sum(), mat, [[1 - p, p], [p, 1 - p]])


@torch.enable_grad()
def fit(seed, count=8):
    traces = [training(seed + i, i, k) for i in range(count) for k in range(8)]
    data = [
        tuple(torch.from_numpy(np.stack(z)) for z in zip(*rows, strict=True))
        for rows in zip(*traces, strict=True)
    ]
    out = []
    for start, step in ((m.initial, m.update), (initial, update)):
        coef = torch.zeros((4, 3), dtype=torch.float64, requires_grad=True)
        optimizer = torch.optim.Adam([coef], lr=0.04)
        for _ in range(48):
            optimizer.zero_grad()
            s = torch.from_numpy(start()).expand(len(traces), -1, -1, -1, -1)
            losses = []
            for obs, sign in data:
                s, mass, _ = step(s, obs, sign, coef)
                losses.append(-torch.log(mass).mean())
            torch.stack(losses).mean().backward()
            optimizer.step()
        out.append((coef).detach())
    return out


def live(events, flag, coef, tag, choose=None):
    s = initial()
    ref = initial()
    law = x.law(flag)
    signs, records = [], []
    for event in events:
        view = fold(s)
        gm = marginal(view)
        pre = q.tools.prepare(event, law, gm.sum(0))
        masks = q.bits(event)
        p = x.forecast(gm, masks, pre[2], pre[4])
        i = (
            x.select(p)
            if choose is None
            else choose(view, pre, masks, p, event[3], signs)
        )
        if tag == "memory":
            alt = x.forecast(marginal(fold(ref)), masks, pre[2], pre[4])
            assert abs(alt - p).max() < 1e-10
            if choose is None:
                assert i == x.select(alt)
        row, known = q.tools.observe(event, pre, i)
        mask = masks[i]
        pack = q.v.packet(row, known, pre[2])
        obs, post = evidence(view, mask, row)
        ans = read(post, mask, pack)
        preds = {tag: ans}
        signs.append(row[6])
        agree = d.match(signs)
        z, rates = transition(s, obs, agree, coef)
        if tag == "memory":
            preds["direct"] = own.answer(alt, i, row[7][1])
            ref = external(ref, obs, agree, coef)
            assert abs(ref - z).max() < 1e-10
            assert (
                q.rank(ans) == q.rank(preds["direct"])
                and abs(ans - preds["direct"]).max() < 1e-10
            )
        records.append(
            Frame(
                row,
                pack,
                mask,
                preds,
                z.tobytes(),
                float(post.sum((1, 3))[MATCH].sum()),
                marginal(post).sum((0, 2)),
                rates,
                view,
            )
        )
        s = z
    return records


def replay(path, coef, omit):
    s = initial()
    signs, states = [], []
    for i, v in enumerate(path, 1):
        obs, post = evidence(fold(s), v.mask, v.row)
        ans = read(post, v.mask, v.pack)
        signs.append(v.row[6])
        s, _ = transition(
            s, np.ones_like(obs) if omit == i else obs, d.match(signs), coef
        )
        states.append((s.tobytes(), ans))
    return states


def validate(path, coef, pivot):
    ref = [(v.after, v.predictions["memory"]) for v in path]
    bad = replay(path, coef, pivot)
    for omit in (None, pivot, None):
        for (s, p), (state, ans) in zip(
            replay(path, coef, omit), ref if omit is None else bad, strict=True
        ):
            assert s == state and p.tobytes() == ans.tobytes()
    return [q.rank(y) != q.rank(p) for (_, y), (_, p) in zip(ref, bad, strict=True)]


def run(seed, k, kind, interrupt, weights, model, bank, models):
    def stream():
        return release(seed, k, kind, interrupt, x.truth(seed, k))

    paths = {
        "memory": live(stream(), k % 2, models[1], "memory"),
        "anchor": live(stream(), k % 2, torch.zeros_like(models[1]), "anchor"),
        "learned": m.live(stream(), k % 2, models[0], "learned"),
        "fixed": m.live(stream(), k % 2, torch.zeros_like(models[0]), "fixed"),
    }
    for v in paths["memory"]:
        controls(v, evidence(v.prior, v.mask, v.row)[1], weights, model, bank)
    damage = validate(paths["memory"], models[1], q.v.c.pivot(seed, k))
    return score(seed, k, kind, interrupt, paths, damage)


def batch(seed, idx, weights, model, bank, models):
    return [
        run(
            seed,
            k,
            q.u.KINDS[(idx + k) % 4],
            (idx + k) % 8 >= 4,
            weights,
            model,
            bank,
            models,
        )
        for k in range(8)
    ]


def study(seeds):
    weights, _ = f.develop(seeds[0] + 30000, 4)
    before = f.snapshot(weights)
    model = b.reader(seeds[0] + 40000, weights)
    bank = lut.catalog(weights)
    models = fit(seeds[0] + 50000)
    reports = [batch(s, i, weights, model, bank, models) for i, s in enumerate(seeds)]
    assert before == f.snapshot(weights)
    return {
        "version": a.version(),
        "batches": reports,
        "fit": [coef.tolist() for coef in models],
    }


if __name__ == "__main__":
    print(json.dumps(study(SEEDS), sort_keys=True, allow_nan=False))
