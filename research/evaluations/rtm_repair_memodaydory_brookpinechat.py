"""Accept an interpretation contrast only if it transfers to unseen development services."""

import json

import numpy as np
import torch
from rtm_repair_memodaydory_maplearchswift import (
    Link,
    a,
    classify,
    d,
    damage,
    expand,
    h,
    initial,
    m,
    moments,
    prepare,
    q,
    read,
    replay,
    samples,
    score,
    train_loss,
    transfer,
    transport,
    variant,
    votes,
    x,
)

SEEDS = range(304101001, 304101009)
ORDER = ("constant", "learned", "reverse", "fixed")


def accept(g, contrast, loss):
    stable = np.mean(g * contrast < 0) >= 0.75
    if len(loss) > 1:
        loss = loss.sum(0) - loss
    return bool(stable and np.all(loss[:, 1:2] < loss[:, [0, 2]]))


def gradients(data, center):
    gradients = []
    for i in range(len(data[0]) // 8):
        w = torch.tensor(center, requires_grad=True)
        loss = train_loss([v[8 * i : 8 * i + 8] for v in data], w)
        gradients.append(torch.autograd.grad(loss, w)[0][1].item())
    return np.array(gradients)


@torch.enable_grad()
def train(first, coef, n=8):
    data = samples(first, coef, n)
    models = {}
    curves = {}
    for key, count in (("memory", 2), ("constant", 1)):
        mask = (torch.arange(2) < count).double()
        z = torch.zeros(2, dtype=torch.float64, requires_grad=True)
        optimizer = torch.optim.Adam([z], lr=0.03)
        curves[key] = []
        for _ in range(8):
            optimizer.zero_grad()
            loss = train_loss(data, z * mask)
            curves[key].append(loss.item())
            loss.backward()
            optimizer.step()
        models[key] = (z * mask).detach().numpy()

    center = models["constant"]
    learned = models.pop("memory")
    models["learned"] = learned
    models["reverse"] = learned * np.array([1.0, -1.0])
    models["fixed"] = np.zeros(2)
    g = gradients(data, center)
    dev = samples(first + 10000, coef, n)
    loss = np.array(
        [
            [
                train_loss(
                    [v[8 * i : 8 * i + 8] for v in dev], torch.from_numpy(models[key])
                ).item()
                for key in ORDER
            ]
            for i in range(n)
        ]
    )
    use = accept(g, learned[1], loss)
    models["memory"] = learned.copy() if use else center.copy()
    return models, {
        "curves": curves,
        "grad": g.tolist(),
        "dev": loss.tolist(),
        "use": use,
    }


def collect(seed, k, kind, interrupt, coef, flips, models, policy):
    events = h.release(seed, k, kind, interrupt, x.truth(seed, k), seed)
    ar, logs = transfer(events, k % 2, flips)
    ref = initial(ar, coef)
    keys = (*ORDER, "memory") if policy == "memory" else (policy, "memory")
    bank = {key: Link(ref, models[key], key) for key in keys}
    entries = []
    error = 0.0
    for event in events:
        pre = prepare(event, x.law(k % 2))
        masks = q.bits(event)
        p, _ = votes(expand(bank[policy].state), masks, pre)
        i = q.rank(p.max(2).sum(1))
        if policy == "memory":
            alt, _ = votes(moments(ref), masks, pre)
            assert i == q.rank(alt.max(2).sum(1))
        row, known = q.tools.observe(event, pre, i)
        mask = masks[i]
        pack = q.v.packet(row, known, pre[2])
        pred = {j: b.see(row, mask, pack) for j, b in bank.items()}
        raw = ref * d.like(row, mask)
        post = raw / raw.sum()
        direct = read(post, mask, pack)
        ref = transport(
            torch.from_numpy(post), torch.from_numpy(models["memory"])
        ).numpy()
        b = bank["memory"]
        y = pred["memory"]
        error = max(
            error,
            float(abs(direct - y).max()),
            float(abs(expand(b.state) - moments(ref)).max()),
        )
        assert q.rank(y) == q.rank(direct) and error < 1e-10
        pred["direct"] = direct
        entries.append((row, mask, pack, pred, b.snap(y)))
    return ar, logs, entries, error


def run(seed, k, kind, interrupt, coef, flips, models):
    paths = [collect(seed, k, kind, interrupt, coef, flips, models, "memory")]
    routes = {"memory": (0, "memory"), "direct": (0, "direct")}
    for tag in ORDER:
        j = 0
        if not np.array_equal(models[tag], models["memory"]):
            j = len(paths)
            paths.append(collect(seed, k, kind, interrupt, coef, flips, models, tag))
        routes[tag] = (j, tag)
        routes["same_" + tag] = (0, tag)
        routes["on_" + tag] = (j, "memory")
    out, _ = score([(b[1], b[2]) for b in paths], routes)
    ar, _, entries, _ = paths[0]
    clean = [(u, y ^ int(f), b) for (u, y, b), f in zip(ar, flips, strict=True)]
    before = [e[4] for e in entries]
    good = replay(clean, coef, models, True, entries)
    assert before == replay(ar, coef, models, False, entries) and good == replay(
        clean, coef, models, True, entries
    )
    changes = sum(
        q.rank(np.frombuffer(u[2])) != q.rank(np.frombuffer(v[2]))
        for u, v in zip(before, good, strict=True)
    )
    out.update(
        kind=kind,
        interrupt=interrupt,
        corrupt=any(flips),
        damage=classify(flips),
        error=max(p[3] for p in paths),
        revised=changes,
        direction=True,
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
        "selection": curves,
        "weights": {k: w.tolist() for k, w in models.items()},
    }


if __name__ == "__main__":
    print(json.dumps(study(SEEDS), sort_keys=True, allow_nan=False))
