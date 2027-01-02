"""Matched training of zero, one and two provenance heads."""

import json
from copy import deepcopy

import rtm_repair_memodaydory_commonredpoll as c
import torch
import torch.nn.functional as F
from rtm_repair_memodaydory_commonredpoll import D, r

SEEDS = range(40401001, 40401004)
TOOLS = torch.tensor(
    [[0.83, 0.88], [0.12, 0.72], [0.6, 0.52], [0.28, 0.14], [0.92, 0.4], [0.06, 0.94]],
    dtype=D,
)


def rand(g, *dims):
    return torch.rand(*dims, dtype=D, generator=g)


def sample(g, tools, k=3):
    n = len(tools)
    state = [torch.randint(k, (n,), generator=g)]
    for _ in range(3):
        keep = rand(g, n) < tools[:, 0]
        other = (state[-1] + torch.randint(1, k, (n,), generator=g)) % k
        state.append(torch.where(keep, state[-1], other))
    path = torch.stack(state, 1)
    tag = torch.where(
        rand(g, n, 4) < tools[:, 1, None],
        path,
        (path + torch.randint(1, k, (n, 4), generator=g)) % k,
    )
    return path, tag


def calibrate(g, tools, n=32, k=3):
    path, tag = sample(g, tools.repeat_interleave(n, 0), k)
    same = (path[:, 1:] == path[:, :-1]).view(len(tools), -1)
    right = (path == tag).view(len(tools), -1)
    return torch.stack(
        [(1 + x.sum(1)).to(D) / (2 + x.shape[1]) for x in (same, right)], 1
    )


def prepare(x):
    z = x["signal"]
    x["x"] = torch.cat(
        (torch.cat((x["last"], z), 2), F.pad(x["q"], (0, 5))[:, None]), 1
    )
    return x


def generate(g, tools, learned, axis, env, k=3):
    n = len(env) * 2
    e = env.repeat_interleave(2)
    q = torch.randint(k, (n // 2,), generator=g).repeat_interleave(2)
    path, tags = sample(g, tools[e], k)
    sign = (2 * r.coins(g, n, 4) - 1).to(D)
    z = axis[None, None, :] * sign[:, :, None] + 0.55 * r.rand(g, n, 4, 5)
    target = torch.full((n,), -1.0, dtype=D)
    for j in range(4):
        target = torch.where(path[:, j] == q, sign[:, j], target)
    last, marg = c.paths(tags, *learned[e].unbind(1), count=k)
    return prepare(
        {
            "signal": z,
            "q": F.one_hot(q, 3).to(D),
            "last": last,
            "marg": marg,
            "y": target,
            "e": e,
        }
    )


def init(g, base, head, h):
    net = deepcopy(base)
    probe = head.clone()
    weight = 0.15 * r.rand(g, 5, 2 * h)
    return net, probe, weight


def weights(model):
    net, head, w = model
    params = [
        v
        for k, v in net.w.items()
        if k.startswith(("model.layers.0.", "model.layers.1."))
    ] + [head]
    if w.numel():
        params.append(w)
    return params


def predict(model, x, mode="write"):
    net, head, w = model
    h = w.shape[1] // 2
    if h == 0 or mode == "off":
        return r.scores(net, head, x["x"])
    values = (x["signal"] @ w).view(-1, 4, h, 2)
    q = x["q"].roll(1, 1) if mode == "reverse" else x["q"]
    mass = x["marg"] if mode == "marginal" else x["last"]
    out, _ = c.run(net, x["x"], values, mass, q, mode)
    return out[:, -1] @ head


def direct(w, x):
    last = (x["last"] * x["q"][:, None]).sum(2)
    return (last * (x["signal"] @ w).sigmoid()).sum(1)


def select(data, i):
    return {k: v[i] for k, v in data.items()}


def bodytrain(model, data, ids):
    params = weights(model)
    for v in params:
        v.requires_grad_(True)
    opt = torch.optim.Adam(params, lr=0.012)
    for i in ids:
        batch = select(data, i)
        opt.zero_grad(set_to_none=True)
        loss = F.softplus(-batch["y"] * predict(model, batch)).mean()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(params, 2.0)
        opt.step()
    opt.zero_grad(set_to_none=True)
    for v in params:
        v.requires_grad_(False)


def directtrain(data, ids):
    w = torch.zeros(5, dtype=D, requires_grad=True)
    opt = torch.optim.Adam([w], lr=0.08)
    for i in ids:
        batch = select(data, i)
        opt.zero_grad(set_to_none=True)
        pred = direct(w, batch)
        loss = (
            F.binary_cross_entropy(pred, (batch["y"] > 0).to(D))
            + 0.001 * w.square().sum()
        )
        loss.backward()
        opt.step()
    return w.detach()


def metrics(test, maps, ref="two"):
    target = test["y"] > 0
    scores = {a: (v > 0) == target for a, v in maps.items()}
    correct = scores[ref]
    source = test["q"].argmax(1)
    rows = {}
    for name, ok in scores.items():
        row = []
        for k in range(6):
            m = test["e"] == k
            row.append(
                [
                    int(ok[m].sum()),
                    int(ok[m].view(-1, 2).all(1).sum()),
                    int((m & correct & ~ok).sum()),
                    int((m & ~correct & ok).sum()),
                ]
            )
        rows[name] = {
            "tools": row,
            "targets": [int(ok[source == j].sum()) for j in range(3)],
        }
    for name, row in rows.items():
        row["leave"] = [
            min(
                sum(
                    r[t] - d[t]
                    for j, (r, d) in enumerate(
                        zip(rows[ref]["tools"], row["tools"], strict=True)
                    )
                    if i != j
                )
                for i in range(6)
            )
            for t in (0, 1)
        ]
    return rows


def setup(seed):
    g, axis, base, head = r.init(seed)
    r.train(g, axis, base, head)
    z = r.rand(g, 5)
    return g, axis, base, head, z / z.norm()


def general(g, axis, n=512):
    x, q, labels = r.streams(g, axis, n)
    return x, r.label(x, q, labels)


def ordinary(net, head, xy):
    x, y = xy
    return int(((r.scores(net, head, x) > 0) == (y > 0)).sum())


def experiment(seed):
    g, axis, base, head, z = setup(seed)
    learned = calibrate(g, TOOLS)
    data = generate(g, TOOLS, learned, z, torch.arange(4).repeat_interleave(256))
    ids = torch.randint(len(data["e"]), (80, 64), generator=g)
    models = [init(g, base, head, h) for h in range(3)]
    for model in models:
        bodytrain(model, data, ids)
    w = directtrain(data, ids)
    test = generate(g, TOOLS, learned, z, torch.arange(6).repeat_interleave(128))
    gen = general(g, axis)
    names = ("standard", "one", "two")
    generic = {"bypass": ordinary(base, head, gen)}
    maps = {"logistic": direct(w, test) - 0.5}
    errors = []
    for name, m in zip(names, models, strict=True):
        generic[name] = ordinary(m[0], m[1], gen)
        maps[name] = predict(m, test)
        if name == "standard":
            continue
        for mode in ("off", "reverse", "marginal", "direct"):
            maps[name + "_" + mode] = predict(m, test, mode)
        exact = maps[name + "_direct"]
        err = float((exact - maps[name]).abs().max())
        assert torch.equal(exact > 0, maps[name] > 0) and err < 1e-10
        errors.append(err)
    return {
        "seed": seed,
        "arms": metrics(test, maps),
        "general": generic,
        "errors": errors,
        "parameters": [sum(p.numel() for p in weights(m)) for m in models],
    }


def study(seeds=SEEDS):
    torch.set_num_threads(1)
    return [experiment(s) for s in seeds]


if __name__ == "__main__":
    print(json.dumps(study(), sort_keys=True, allow_nan=False))
