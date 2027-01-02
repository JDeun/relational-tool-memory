"""Compare autonomous validation with random requests using the same services."""

import json

import numpy as np
import torch
from rtm_repair_memodaydory_heatherbaypipit import (
    BASE,
    SHAPES,
    STEPS,
    Filter,
    Gate,
    a,
    classify,
    d,
    damage,
    grade,
    h,
    live,
    loss_at,
    m,
    q,
    read,
    restore,
    samples,
    transfer,
    variant,
    x,
)
from rtm_repair_memodaydory_sandbankdove import neural, policy

SEEDS = range(297101001, 297101009)
TAGS = ("memory", "original", "instant")
RUN = (
    *TAGS,
    "random",
    "fixed",
    "ablated",
    "negative",
    "once",
    "six",
    "discard",
    "smooth",
)


@torch.no_grad()
def validate(first, n, tag, coef, weights):
    log = []
    for i in range(n):
        seed = first + i
        for k in range(8):
            events = h.release(
                seed,
                k,
                q.u.KINDS[(i + k) % 4],
                (i + k) % 8 >= 4,
                x.truth(seed, k),
                seed,
            )
            archive, _ = transfer(events, k % 2, damage(seed, k, variant(first, k, i)))
            banks = [
                Gate(archive, coef, {"memory": weights}, key) for key in (tag, "fixed")
            ]
            for event in events:
                g = banks[0].prior
                pre = q.tools.prepare(event, x.law(k % 2), g.sum(0))
                masks = q.bits(event)
                idx = x.select(x.forecast(g, masks, pre[2], pre[4]))
                row, known = q.tools.observe(event, pre, idx)
                mask = masks[idx]
                obs = d.like(row, mask)
                log.append([-np.log((agent.prior * obs).sum()) for agent in banks])
                pack = q.v.packet(row, known, pre[2])
                for agent in banks:
                    agent.predict(row, mask, pack)
    assert len(log) == n * 8 * 20
    return np.mean(log, axis=0)


@torch.enable_grad()
def learn(first, coef, n=8):
    data = samples(first, coef, n)
    nv = min(4, n)
    held = samples(first + 10000, coef, nv)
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

    stats = {"loss": {}, "grid": {}, "random": {}, "absolute": {}}
    for tag in TAGS:
        params = [
            t.clone().requires_grad_()
            for t in (init[-1:] if tag == "constant" else init)
        ]
        optimizer = torch.optim.Adam(params, lr=0.01)
        best = None
        plain = None
        curve = []
        grid = []
        for step in range(65):
            if step in STEPS:
                with torch.no_grad():
                    randomloss = loss_at(held, params, tag).item()
                copy = [p.detach().numpy().copy() for p in params]
                trial = validate(first + 10000, nv, tag, coef, copy)
                val = float(trial[0] - trial[1])
                stats["random"].setdefault(tag, []).append(randomloss)
                stats["absolute"].setdefault(tag, []).append(trial.tolist())
                grid.append(val)
                if plain is None or randomloss < plain[0]:
                    plain = (randomloss, copy)
                if best is None or val < best[0]:
                    best = (val, copy)
            if step == 64:
                break
            optimizer.zero_grad()
            loss = loss_at(data, params, tag)
            curve.append(loss.item())
            loss.backward()
            optimizer.step()
        models[tag] = best[1]
        if tag == "memory":
            models["random"] = plain[1]
        stats["loss"][tag] = curve
        stats["grid"][tag] = grid
    return models, stats


def run(seed, k, kind, interrupt, coef, flips, models):
    paths = {}
    errors = []
    for tag in RUN:
        events = h.release(seed, k, kind, interrupt, x.truth(seed, k), seed)
        archive, logs = transfer(events, k % 2, flips)
        if tag in ("once", "six", "discard"):
            e, err = live(
                events, archive, k % 2, coef, "memory" if tag == "six" else tag
            )
        elif tag == "smooth":
            e, agent = policy(events, archive, k % 2, coef, tag)
            err = agent.err
        else:
            e, err, cost = neural(events, archive, k % 2, models, tag, coef)
            if tag == "memory":
                loss = cost
        paths[tag] = (archive, logs, e)
        errors.append(err)
    archive, _, main = paths["memory"]
    plain = Filter(archive, coef, "once", verify=False)
    fixed = Gate(archive, coef, models, "fixed")
    now = Gate(archive, coef, models, "instant")
    costs = []
    for row, mask, pack, pred, _ in main:
        l = d.like(row, mask)
        costs.append(-np.log((l * fixed.prior).sum()))
        pred["shared_once"] = read(plain.advance([l], row[6]), mask, pack)
        pred["shared_fixed"] = fixed.predict(row, mask, pack)[0]["fixed"]
        pred["shared_instant"] = now.predict(row, mask, pack)[0]["instant"]
    out = grade(paths)
    changes = restore(archive, main, models, flips, [v[-1] for v in main], coef)
    out.update(
        kind=kind,
        interrupt=interrupt,
        corrupt=any(flips),
        damage=classify(flips),
        error=max(errors),
        revised=changes,
        nll=[loss, float(np.mean(costs))],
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
            damage(first + i, k, variant(first, k, i)),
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
