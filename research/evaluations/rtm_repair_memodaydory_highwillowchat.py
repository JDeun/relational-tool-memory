"""Select transition checkpoints on unseen services before autonomous evaluation."""

import json

import numpy as np
import torch
from rtm_repair_memodaydory_brillcreekjay import (
    BASE,
    SHAPES,
    TAGS,
    Filter,
    Gate,
    a,
    assignment,
    collect,
    d,
    forward,
    grade,
    h,
    live,
    m,
    move,
    q,
    read,
    restore,
    training,
    x,
)

SEEDS = range(295101001, 295101009)
RUN = (
    "memory",
    "late",
    "isolated",
    "ablated",
    "negative",
    "fixed",
    "full",
    "plain",
    "separate",
    "discard",
)


@torch.no_grad()
def score(data, params, tag):
    start, e, r, l = data
    state = e.new_zeros(len(e), 16)
    errors = []
    prior = start
    for j in range(24):
        state, logits = forward(state, e[:, j], r[:, j], params, tag)
        if j >= 4:
            joint = prior * l[:, j - 4].reshape(-1, 2, 10, 2)
            norm = joint.sum((1, 2, 3))
            errors.append(-norm.log().mean())
            prior = move(joint / norm[:, None, None, None], logits)
    loss = torch.stack(errors).mean()
    return loss.item()


@torch.enable_grad()
def learn(first, coef, n=8):
    sample = [
        training(first + i, i, k, assignment(first, k)[i], coef)
        for i in range(n)
        for k in range(8)
    ]
    start, e, r, l = [torch.from_numpy(np.stack(z)) for z in zip(*sample, strict=True)]
    validation = [
        training(first + 10000 + i, i, k, assignment(first + 10000, k)[i], coef)
        for i in range(n)
        for k in range(8)
    ]
    held = [torch.from_numpy(np.stack(z)) for z in zip(*validation, strict=True)]
    rng = a.stream(first, 137, 0)
    init = [
        torch.from_numpy(
            rng.normal(size=z) / np.sqrt(z[0]) if len(z) > 1 else np.zeros(z)
        )
        for z in SHAPES
    ]
    init[-2] = torch.zeros_like(init[-2])
    init[-1] = torch.from_numpy(BASE.copy())
    assert sum(v.numel() for v in init) == 628
    models = {}
    stats = {
        "vary": int((r[:, 4:].std(-1) > 1e-10).sum()),
        "nonzero": int((r[:, 4:].abs().sum(-1) > 1e-10).sum()),
        "loss": {},
    }
    for tag in TAGS:
        params = [t.clone().requires_grad_() for t in init]
        optimizer = torch.optim.Adam(params, lr=0.01)
        curve = []
        best, grid = None, []
        for step in range(65):
            if step in (0, 4, 8, 16, 32, 64):
                val = score(held, params, tag)
                grid.append(val)
                if best is None or val < best[0]:
                    best = (val, [p.detach().numpy().copy() for p in params])
            if step == 64:
                break
            optimizer.zero_grad()
            state = e.new_zeros(len(sample), 16)
            errors = []
            prior = start
            for j in range(24):
                state, logits = forward(state, e[:, j], r[:, j], params, tag)
                if j >= 4:
                    joint = prior * l[:, j - 4].reshape(-1, 2, 10, 2)
                    norm = joint.sum((1, 2, 3))
                    errors.append(-norm.log().mean())
                    prior = move(joint / norm[:, None, None, None], logits)
            loss = torch.stack(errors).mean()
            curve.append(loss.item())
            loss.backward()
            optimizer.step()
        models[tag] = best[1]
        stats.setdefault("grid", {})[tag] = grid
        if tag == "memory":
            models["full"] = [p.detach().numpy() for p in params]
        stats["loss"][tag] = curve
    return models, stats


def neural(events, archive, flag, models, tag, coef):
    agent = Gate(archive, coef, models, tag)
    law = x.law(flag)
    entries = []
    for event in events:
        g = agent.prior.reshape(2, 10, 2)
        pre = q.tools.prepare(event, law, g.sum(0))
        masks = q.bits(event)
        p = x.forecast(g, masks, pre[2], pre[4])
        idx = x.select(p)
        if tag == "memory":
            alt = x.forecast(agent.direct.reshape(2, 10, 2), masks, pre[2], pre[4])
            agent.err = max(agent.err, float(abs(p - alt).max()))
            assert idx == x.select(alt) and agent.err < 1e-10
        row, known = q.tools.observe(event, pre, idx)
        pack = q.v.packet(row, known, pre[2])
        mask = masks[idx]
        ans, snap = agent.predict(row, mask, pack)
        if tag != "memory":
            ans = {"memory": ans[tag]}
        entries.append((row, mask, pack, ans, snap))
    return entries, agent.err


def run(seed, k, kind, interrupt, coef, corrupt, models):
    paths = {}
    errors = []
    for tag in RUN:
        events = h.release(seed, k, kind, interrupt, x.truth(seed, k), seed)
        archive, logs = collect(events, k % 2, corrupt)
        if tag in ("plain", "separate", "discard"):
            e, err = live(events, archive, k % 2, coef, tag)
        else:
            e, err = neural(events, archive, k % 2, models, tag, coef)
        paths[tag] = (archive, logs, e)
        errors.append(err)
    archive, _, main = paths["memory"]
    plain = Filter(archive, coef, "memory", verify=False)
    iso = Gate(archive, coef, models, "isolated")
    for row, mask, pack, pred, _ in main:
        pred["shared_plain"] = read(
            plain.advance([d.like(row, mask)], row[6]), mask, pack
        )
        pred["shared_isolated"] = iso.predict(row, mask, pack)[0]["isolated"]
    out = grade(paths)
    changes = restore(archive, main, models, [corrupt] * 4, [v[-1] for v in main], coef)
    first = {
        tag: next((j + 5 for j in range(20) if p[2][j][0][2] != main[j][0][2]), 0)
        for tag, p in paths.items()
    }
    out.update(
        kind=kind,
        interrupt=interrupt,
        corrupt=corrupt,
        error=max(errors),
        revised=changes,
        first=first,
    )
    return out


def batch(first, i, coef, models):
    return [
        run(
            first + i,
            k,
            q.u.KINDS[(i + k) % 4],
            (i + k) % 8 >= 4,
            coef,
            assignment(first, k)[i],
            models,
        )
        for k in range(8)
    ]


def study(seeds):
    assert len(seeds) == 8 and list(seeds) == list(range(seeds[0], seeds[0] + 8))
    fit = m.fit(seeds[0] + 50000)
    models, stats = learn(seeds[0] + 60000, fit[1])
    reports = [batch(seeds[0], i, fit[1], models) for i in range(8)]
    return {
        "version": a.version(),
        "batches": reports,
        "fit": [v.tolist() for v in fit],
        "stats": stats,
        "models": {k: [v.tolist() for v in vs] for k, vs in models.items()},
    }


if __name__ == "__main__":
    print(json.dumps(study(SEEDS), sort_keys=True, allow_nan=False))
