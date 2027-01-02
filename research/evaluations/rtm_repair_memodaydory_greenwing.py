"""Frozen three-layer memory read during an unrelated retrieval task."""

import json
from random import Random

import rtm_repair_memodaydory_reedfinch as d
import rtm_repair_memodaydory_stonefinch as a
import torch
import torch.nn.functional as F
from rtm_repair_memodaydory_reedfinch import r

D = r.D
SEEDS = range(41601001, 41601004)
TRAIN = (0, 3, 4, 7)
AT = 6


def stream(g, n):
    x = 0.12 * r.rand(g, n, 8, 8)
    s = (r.coins(g, n, 2) * 2 - 1).to(D)
    x[:, 0, 0] = 2
    x[:, 1, 1] = 2
    x[:, :2, 2] = 1.5 * s
    x[:, 2:6, 3] = 1.0
    x[:, 2:6, 4] = (r.coins(g, n, 4) * 2 - 1).to(D)
    x[:, 2:6, 5] = torch.randint(4, (n, 4), generator=g).to(D) - 1.5
    x[:, 6, 6] = 2.0
    x[:, 6, 5] = (r.coins(g, n) * 2 - 1).to(D)
    select = r.coins(g, n)
    x[:, 7, :2] = 2 * F.one_hot(select, 2).to(D)
    x[:, 7, 7] = 2.0
    return x, s[torch.arange(n), select]


def hidden(net, x):
    return net.layer(net.layer(x, 0), 1)


def pretrain(g, net, w):
    x, truth = stream(g, 2048)
    params = [
        v
        for k, v in net.w.items()
        if k.startswith(tuple(f"model.layers.{j}." for j in range(3)))
    ] + [w]
    for v in params:
        v.requires_grad_(True)
    opt = torch.optim.Adam(params, lr=0.015)
    for _ in range(160):
        ids = torch.randint(len(x), (64,), generator=g)
        opt.zero_grad(set_to_none=True)
        scores = net.layer(hidden(net, x[ids]), 2)[:, -1] @ w
        loss = F.softplus(-scores * truth[ids]).mean()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(params, 1.0)
        opt.step()
    opt.zero_grad(set_to_none=True)
    for v in params:
        v.requires_grad_(False)


def instance(rng, model, table, choice):
    ra, rb, (m, n) = model
    i, j = rng.choice(a.HIDDEN)
    events = []
    obs = ()
    for k in range(4):
        if k:
            if rng.random() < ra:
                i = -i
            if rng.random() < rb:
                j = -j
        act = a.PREFIX[k] if k < 3 else choice[obs]
        z = a.execute(rng, (i, j), act, m, n)
        events.append((z, a.ACTIONS.index(act) - 1.5))
        obs += (z,)
    w = table[obs[:3], act, obs[-1]]
    return events, [p / sum(w) for p in w], (i, j)


def calibration(rng, count=128):
    out = []
    for model in a.GRID:
        table = a.blend(a.fit([a.record(rng, model) for _ in range(count)]))
        out.append((table, a.plan(table)[0]))
    return out


def generate(g, rng, tables, worlds, count):
    rows = [instance(rng, a.GRID[k], *tables[k]) for k in worlds for _ in range(count)]
    events, masses, target = zip(*rows, strict=True)
    n = len(rows)
    x, y = stream(g, n * 2)
    x[:, 2:6, 4:6] = torch.tensor(events, dtype=D).repeat_interleave(2, 0)
    role = torch.arange(n * 2) % 2
    x[:, AT, 5] = role.to(D) * 2 - 1
    z = torch.tensor(masses, dtype=D).repeat_interleave(2, 0)
    feature = ((z - 0.25)[:, None] * F.one_hot(role, 2)[:, :, None]).flatten(1)
    direct = (z @ torch.tensor(a.HIDDEN, dtype=D))[torch.arange(2 * n), role]
    return {
        "x": x,
        "y": y,
        "t": torch.tensor(target, dtype=D).flatten(),
        "e": torch.tensor(worlds).repeat_interleave(count * 2),
        "f": feature,
        "direct": direct,
    }


def fit(g, net, data):
    x = hidden(net, data["x"])
    prior = d.common(net, x, AT)
    w = (0.05 * r.rand(g, 8, 8)).requires_grad_(True)
    h = (0.05 * r.rand(g, 8)).requires_grad_(True)
    opt = torch.optim.Adam([w, h], lr=0.05)
    for _ in range(96):
        ids = torch.randint(len(x), (64,), generator=g)
        opt.zero_grad(set_to_none=True)
        z = x[ids, AT] + data["f"][ids] @ w
        state = tuple(t[ids] for t in prior)
        logits = d.step(net, z, state)[0] @ h
        loss = F.softplus(-data["t"][ids] * logits).mean() + 0.0002 * w.square().sum()
        loss.backward()
        opt.step()
    return w.detach(), h.detach()


def delta(pred, reference, truth):
    now = (pred > 0) == (truth > 0)
    was = (reference > 0) == (truth > 0)
    return {
        "hit": int(now.sum()),
        "fix": int((now & ~was).sum()),
        "lost": int((was & ~now).sum()),
        "max_error": float((pred - reference).abs().max()),
    }


def metrics(scores, truth, e, ref="read"):
    mask = {k: ((v > 0) == (truth > 0)).reshape(-1, 2) for k, v in scores.items()}
    result = {}
    for name, ok in mask.items():
        rows = []
        for j in range(8):
            idx = e[::2] == j
            m = ok[idx]
            rows.append(
                [
                    int(m.sum()),
                    int(m.all(1).sum()),
                    int(m[:, 0].sum()),
                    int(m[:, 1].sum()),
                ]
            )
        result[name] = {
            "rows": rows,
            "fix": int((mask[ref] & ~ok).sum()),
            "lost": int((~mask[ref] & ok).sum()),
        }
    for name, arm in result.items():
        arm["leave"] = [
            min(
                sum(
                    a[k] - b[k]
                    for j, (a, b) in enumerate(
                        zip(result[ref]["rows"], arm["rows"], strict=True)
                    )
                    if i != j
                )
                for i in range(8)
            )
            for k in range(4)
        ]
    return result


def evaluate(net, head, test, w, h):
    x = test["x"]
    mid = hidden(net, x)
    delta_x = test["f"] @ w
    rows = d.variants(net, mid, AT, mid[:, AT] + delta_x)
    scores = {k: v[:, 0] @ h for k, v in rows.items()}
    scores["posterior"] = test["direct"]
    prior = d.common(net, mid, AT)
    scores["reverse"] = d.step(net, mid[:, AT] - delta_x, prior)[0] @ h
    actual = net.layer(mid, 2)
    base = actual[:, -1] @ head
    swapped = x.clone()
    swapped[:, :2, 2] *= -1
    other = net.layer(hidden(net, swapped), 2)[:, -1] @ head
    ordinary = {k: delta(v[:, -1] @ head, base, test["y"]) for k, v in rows.items()}
    ordinary["negate"] = delta(other, base, test["y"])
    err = float((scores["read"] - scores["commit"]).abs().max())
    assert err < 1e-10 and torch.equal(scores["read"] > 0, scores["commit"] > 0)
    assert torch.equal(rows["native"][:, 1:], rows["read"][:, 1:]) and torch.equal(
        rows["read"][:, 1:], rows["restore"][:, 1:]
    )
    assert ordinary["read"]["max_error"] < 1e-10
    n = len(base)
    hit = ordinary["native"]["hit"]
    return {
        "count": n,
        "ordinary": ordinary,
        "qualified": hit >= n * 0.75 and hit - ordinary["negate"]["hit"] >= n * 0.20,
        "error": err,
        "tool": metrics(scores, test["t"], test["e"]),
    }


def experiment(seed):
    rng = Random(seed)
    g, _, net, head = r.init(seed)
    pretrain(g, net, head)
    tables = calibration(rng)
    train = generate(g, rng, tables, TRAIN, 128)
    w, h = fit(g, net, train)
    test = generate(g, rng, tables, range(8), 96)
    return dict(seed=seed, **evaluate(net, head, test, w, h))


def study(seeds=SEEDS):
    torch.set_num_threads(1)
    return [experiment(seed) for seed in seeds]


if __name__ == "__main__":
    print(json.dumps(study(), sort_keys=True, allow_nan=False))
