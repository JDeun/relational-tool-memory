"""Learn gated evidence transport between two relation channels."""

import json

import numpy as np
import rtm_repair_memodaydory_greenmountpipit as two
import torch
from rtm_repair_memodaydory_greenmountpipit import a, b, c, d, f, lut, own, q, x

SEEDS = range(285101001, 285101009)


def rates(n):
    return (
        3 / (20 - 3 * (n - 6)) if 6 <= n <= 10 else 0.0,
        2 / (15 - 2 * (n - 15)) if 15 <= n <= 19 else 0.0,
        0.46 if 6 <= n < 16 else 0.42,
    )


def transition(state, obs, agree, n, coef):
    z = state * obs[:, None]
    post = z / z.sum((1, 2, 3, 4), keepdim=True)
    group = post.sum((1, 2, 4))
    shift = (group - state.sum((1, 2, 4))).abs().sum(1)
    features = torch.stack(
        [torch.ones_like(agree), group.square().sum(1), shift, agree], 1
    )
    logits = features @ coef
    base = state.new_tensor(rates(n))
    exp = base * logits.exp()
    gate = exp / (1 - base + exp)
    u, v, p = [gate[:, i, None, None, None] for i in range(3)]
    left, right = post.unbind(1)
    new_left = (1 - u) * left + 0.5 * v * (right[:, :, d.BACK] + right[:, :, d.INDEX])
    new_right = (1 - v) * right + u * left[:, :, d.BACK]
    moved = torch.stack((new_left, new_right), 1)
    return moved * (1 - p[:, None]) + moved.flip(-1) * p[:, None]


@torch.enable_grad()
def fit(seed, count=8):
    traces = [d.teacher(seed + i, i, k) for i in range(count) for k in range(8)]
    data = [
        tuple(torch.from_numpy(np.stack(z)) for z in zip(*rows, strict=True))
        for rows in zip(*traces, strict=True)
    ]
    assert len(data) == 23
    models = []
    for double in (False, True):
        coef = torch.zeros((4, 3), dtype=torch.float64, requires_grad=True)
        optimizer = torch.optim.Adam([coef], lr=0.04)
        for _ in range(48):
            optimizer.zero_grad()
            s = torch.full_like(data[0][0], 0.025)
            if double:
                s = torch.stack((s, torch.zeros_like(s)), 1)
            losses = []
            for n, (obs, agree, target) in enumerate(data, 1):
                if double:
                    s = transition(s, obs, agree, n, coef)
                    gm = s.sum(1)
                else:
                    s = d.step(s, obs, agree, n, coef, True)
                    gm = s
                losses.append((gm - target).square().mean())
            torch.stack(losses).mean().backward()
            optimizer.step()
        models.append(coef.detach().clone())
    return models


def external(state, obs, agree, n, coef):
    post = state * obs
    post /= post.sum()
    g = post.sum((0, 1, 3))
    z = np.array([1.0, g @ g, abs(g - state.sum((0, 1, 3))).sum(), agree]) @ coef
    base = np.array(rates(n))
    u, v, p = base / (base + (1 - base) * np.exp(-z))
    eye = np.eye(10)
    first = eye[c.FIRST]
    matrix = np.block(
        [
            [(1 - u) * eye, u * first],
            [0.5 * v * (eye[c.BACK] + eye[c.AGAIN]), (1 - v) * eye],
        ]
    )
    return np.einsum(
        "chgm,cgjk,ml->jhkl",
        post,
        matrix.reshape(2, 10, 2, 10),
        [[1 - p, p], [p, 1 - p]],
    )


def advance(state, obs, signs, coef):
    return transition(
        torch.from_numpy(state[None]),
        torch.from_numpy(obs[None]),
        torch.tensor([d.match(signs)], dtype=torch.float64),
        len(signs),
        coef,
    ).numpy()[0]


def live(events, flag, coef):
    s = two.initial()
    signs = []
    ref = two.initial()
    law = x.law(flag)
    records = []
    error = 0.0
    for n, event in enumerate(events, 1):
        gm = s.sum(0)
        pre = q.tools.prepare(event, law, gm.sum(0))
        masks = q.bits(event)
        p = x.forecast(gm, masks, pre[2], pre[4])
        other = x.forecast(ref.sum(0), masks, pre[2], pre[4])
        act = x.select(p)
        assert act == x.select(other)
        row, known = q.tools.observe(event, pre, act)
        pack = q.v.packet(row, known, pre[2])
        mask = masks[act]
        post = x.decode(gm, mask, row[3])
        ans = post.ravel() @ pack[2]
        alt = own.answer(other, act, row[7][1])
        assert q.rank(ans) == q.rank(alt)
        obs = d.like(row, mask)
        signs.append(row[6])
        s = advance(s, obs, signs, coef)
        ref = external(ref, obs, d.match(signs), n, coef.numpy())
        error = max(
            error,
            float(np.max(abs(s - ref))),
            float(np.max(abs(ans - alt))),
            float(np.max(abs(p - other))),
        )
        assert error < 1e-10 and s.size == 80 and ref.size == 80
        records.append(
            (
                row,
                pack,
                mask,
                {"memory": ans, "direct": alt},
                post,
                masks,
                pre[2],
                s.tobytes(),
            )
        )
    return records, error


def replay(records, omit, coef):
    s = two.initial()
    signs = []
    frames = []
    for n, (row, pack, mask, *_) in enumerate(records, 1):
        ans = x.decode(s.sum(0), mask, row[3]).ravel() @ pack[2]
        obs = d.like(row, mask)
        signs.append(row[6])
        s = advance(s, np.ones_like(obs) if omit == n else obs, signs, coef)
        frames.append((s.tobytes(), ans))
    return frames


def check(records, pivot, coef):
    ref = [(z[7], z[3]["memory"]) for z in records]
    bad = replay(records, pivot, coef)
    for omit in (None, pivot, None):
        for (s, p), (target, y) in zip(
            replay(records, omit, coef), ref if omit is None else bad, strict=True
        ):
            assert s == target and p.tobytes() == y.tobytes()
    return [q.rank(r[1]) != q.rank(z[1]) for r, z in zip(ref, bad, strict=True)]


def run(seed, k, kind, interrupt, weights, model, bank, models):
    def stream():
        return x.release(seed, k, kind, interrupt, x.truth(seed, k))

    path, error = live(stream(), k % 2, models[1])
    small, _ = two.live(stream(), k % 2)
    for r in small:
        r[3]["two"] = r[3].pop("memory")
        del r[3]["direct"]
    paths = {"memory": path, "two": small, **two.baselines(stream, k % 2, models[0])}
    losses = {
        name: own.diagnose(rows, name, weights, model, bank)
        for name, rows in paths.items()
    }
    damage = check(path, q.v.c.pivot(seed, k), models[1])
    result = own.report(
        seed,
        k,
        kind,
        interrupt,
        [[(r[0], r[3]) for r in rows] for rows in paths.values()],
        damage,
    )
    result.update(loss=losses, error=error, training=True)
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
