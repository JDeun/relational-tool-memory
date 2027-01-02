"""Learn transport and mode gates by imitating a public-history filter."""

import json

import numpy as np
import rtm_repair_memodaydory_driftmeadowchat as c
import torch
from rtm_repair_memodaydory_driftmeadowchat import a, b, f, lut, prev, q, x

SEEDS = range(282701001, 282701009)
INDEX = torch.tensor(np.argsort(c.AGAIN))
BACK = torch.tensor(c.BACK)
MATRICES = np.eye(10)[[c.FIRST, c.AGAIN]]


def like(row, mask):
    return np.stack([row[3], q.swap(row[3], mask)])


def match(signs):
    return 0.0 if len(signs) < 2 else 1.0 if signs[-1] == signs[-2] else -1.0


def teacher(seed, i, k):
    s = x.prior()
    signs = []
    traces = []
    events = x.release(
        seed, k, q.u.KINDS[(i + k) % 4], (i + k) % 8 >= 4, x.truth(seed, k)
    )
    laws = x.law(k % 2)
    for event in events:
        gm = x.marginal(s)
        pre = q.tools.prepare(event, laws, gm.sum(0))
        masks = q.bits(event)
        act = x.select(x.forecast(gm, masks, pre[2], pre[4]))
        row, _ = q.tools.observe(event, pre, act)
        signs.append(row[6])
        s = x.update(s, row[3], masks[act], signs)
        traces.append((like(row, masks[act]), match(signs), x.marginal(s)))
        if len(signs) == 23:
            break
    return traces


def step(state, obs, agree, n, coef, dynamic):
    raw = state * obs
    post = raw / raw.sum((1, 2, 3), keepdim=True)
    new = post.sum((1, 3))
    confidence = new.square().sum(1)
    change = (new - state.sum((1, 3))).abs().sum(1)
    features = torch.stack(
        [
            torch.ones_like(agree),
            dynamic * confidence,
            dynamic * change,
            dynamic * agree,
        ],
        1,
    )
    z = features @ coef
    if 6 <= n <= 10:
        frac = torch.sigmoid(z[:, 0] + np.log(0.15 / 0.85))[:, None, None, None]
        moved = post + frac * (post[:, :, BACK] - post)
    elif 15 <= n <= 19:
        frac = torch.sigmoid(z[:, 1] + np.log(0.1 / 0.9))[:, None, None, None]
        moved = post + frac * (0.5 * (post[:, :, BACK] + post[:, :, INDEX]) - post)
    else:
        moved = post
    v = 0.46 if 6 <= n < 16 else 0.42
    flip = torch.sigmoid(z[:, 2] + np.log(v / (1 - v)))[:, None, None, None]
    return moved * (1 - flip) + moved.flip(-1) * flip


@torch.enable_grad()
def fit(seed, count=8):
    traces = [teacher(seed + i, i, k) for i in range(count) for k in range(8)]
    data = [
        tuple(torch.from_numpy(np.stack(z)) for z in zip(*rows, strict=True))
        for rows in zip(*traces, strict=True)
    ]
    assert len(data) == 23
    models = []
    for dynamic in (True, False):
        coef = torch.zeros((4, 3), dtype=torch.float64, requires_grad=True)
        optimizer = torch.optim.Adam([coef], lr=0.04)
        for _ in range(48):
            optimizer.zero_grad()
            s = torch.full_like(data[0][0], 0.025)
            losses = []
            for n, (obs, agree, target) in enumerate(data, 1):
                s = step(s, obs, agree, n, coef, dynamic)
                losses.append((s - target).square().mean())
            loss = torch.stack(losses).mean()
            loss.backward()
            optimizer.step()
        models.append(coef.detach().clone())
    assert not models[1][1:].any()
    return models


def external(state, obs, agree, n, coef):
    post = state * obs
    post /= post.sum()
    w = post.sum((0, 2))
    z = np.array([1.0, w @ w, abs(w - state.sum((0, 2))).sum(), agree]) @ coef

    def gate(p, i):
        return p / (p + (1 - p) * np.exp(-z[i]))

    matrix = np.eye(10)
    if 6 <= n <= 10:
        matrix += gate(0.15, 0) * (MATRICES[0] - np.eye(10))
    elif 15 <= n <= 19:
        matrix += gate(0.1, 1) * (MATRICES.mean(0) - np.eye(10))
    v = gate(0.46 if 6 <= n < 16 else 0.42, 2)
    return np.einsum("hgm,gj,mk->hjk", post, matrix, [[1 - v, v], [v, 1 - v]])


def adaptive(records, coef, dynamic, omit=None):
    s = torch.full((1, 2, 10, 2), 0.025, dtype=torch.float64)
    independent = s.numpy()[0].copy()
    signs, frames = [], []
    for n, (row, pack, mask, _, joint, _) in enumerate(records, 1):
        state = s.numpy()[0]
        post = x.decode(state, mask, row[3])
        ans = post.ravel() @ pack[2]
        obs = like(row, mask)
        w = (state[1] * obs[1]).sum() / (state * obs).sum()
        estimates = prev.regret(joint, w, ans)
        # Full external sum and transition with the same learned coefficients.
        mass = independent * obs
        den = mass.sum()
        mixed = mass[0] + q.swap(mass[1], mask)
        alt = (mixed.ravel()[:, None] * pack[2]).sum(0) / den
        assert abs(ans - alt).max() < 1e-10 and q.rank(ans) == q.rank(alt)
        signs.append(row[6])
        agree = match(signs)
        if n == omit:
            obs = np.ones_like(obs)
        independent = external(independent, obs, agree, n, coef.numpy())
        s = step(
            s,
            torch.from_numpy(obs[None]),
            torch.tensor([agree], dtype=torch.float64),
            n,
            coef,
            dynamic,
        )
        assert np.max(abs(s.numpy()[0] - independent)) < 1e-10
        frames.append((s.numpy().tobytes(), ans, alt, estimates))
    return frames


def run(seed, k, kind, interrupt, weights, model, bank, models):
    records, ref = x.live(
        x.release(seed, k, kind, interrupt, x.truth(seed, k)),
        k % 2,
        weights,
        model,
        bank,
    )
    pivot = q.v.c.pivot(seed, k)
    bad = x.check(records, ref, pivot - 1)
    loss = {}
    fixed = c.compact(records, "timed")
    loss["timed"] = [row[2] for row in fixed]
    for record, (_, ans, _) in zip(records, fixed, strict=True):
        record[3]["timed"] = ans
    for key, coef in zip(("adaptive", "clock_only"), models, strict=True):
        frames = adaptive(records, coef, key == "adaptive")
        loss[key] = [frame[-1] for frame in frames]
        for r, frame in zip(records, frames, strict=True):
            r[3][key] = frame[1]
            if key == "adaptive":
                r[3]["explicit"] = frame[2]
        if key == "adaptive":
            wrong = adaptive(records, coef, True, pivot)
            for omit in (None, pivot, None):
                check = adaptive(records, coef, True, omit)
                for v, z in zip(check, frames if omit is None else wrong, strict=True):
                    assert v[0] == z[0] and v[1].tobytes() == z[1].tobytes()
            changed = sum(
                q.rank(v[1]) != q.rank(z[1]) for v, z in zip(frames, wrong, strict=True)
            )
    result = x.report(seed, k, kind, interrupt, records, bad)
    result.update(loss=loss, omitted=changed)
    return result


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
