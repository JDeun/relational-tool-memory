"""Frozen reader with conditional tool heads, shared scoring and early exit."""

import json

import rtm_repair_memodaydory_wagtailbird as t
import torch
import torch.nn.functional as F
from rtm_repair_memodaydory_wagtailbird import D, c, r

SEEDS = range(40601001, 40601004)
TOOLS = torch.tensor(
    [
        [0.72, 0.84],
        [0.17, 0.63],
        [0.57, 0.19],
        [0.42, 0.91],
        [0.08, 0.38],
        [0.94, 0.78],
    ],
    dtype=D,
)


def evidence(raw, k, change=False):
    tags = raw["tags"].clone()
    if change:
        tags[:, 1] = (tags[:, 1] + 1) % k
    last, marg = c.paths(tags, *raw["params"].unbind(1), count=k)
    return t.prepare(dict(raw, last=last, marg=marg))


def data(g, k, params, env, axis):
    e = env.repeat_interleave(2)
    addresses, tags = t.sample(g, TOOLS[e], k)
    q = torch.randint(k, (len(env),), generator=g).repeat_interleave(2)
    bits = (r.coins(g, len(e), 4) * 2 - 1).to(D)
    x = bits[:, :, None] * axis + 0.55 * r.rand(g, len(e), 4, 5)
    y = torch.full_like(bits[:, 0], -1.0)
    for j in range(4):
        y = torch.where(addresses[:, j] == q, bits[:, j], y)
    raw = {
        "e": e,
        "tags": tags,
        "params": params[e],
        "signal": x,
        "q": F.one_hot(q, 3).to(D),
        "y": y,
    }
    return evidence(raw, k)


def joined(groups):
    return {key: torch.cat([v[key] for v in groups]) for key in groups[0]}


def projected(obs, w, h):
    z = obs["signal"] @ w
    u = [z.sigmoid(), torch.ones_like(z), z, z.tanh()]
    return torch.stack(u[: 2 * h], 2).reshape(-1, 4, h, 2)


def early(obs, w):
    values = projected(obs, w, 1)
    s = c.update(values, obs["last"], "write")[:, 0]
    return (s[:, :, 0] * obs["q"]).sum(1) - 0.5


def out(net, obs, w, h, method="write"):
    if not h:
        return c.plain(net, obs["x"])[:, -1]
    u, _ = c.run(net, obs["x"], projected(obs, w, h), obs["last"], obs["q"], method)
    return u[:, -1]


def fit(net, obs, w, h, ids):
    head = torch.zeros(9, dtype=D, requires_grad=True)
    opt = torch.optim.Adam([head], lr=0.06)
    x = F.pad(out(net, obs, w, h), (0, 1), value=1.0)
    for i in ids:
        opt.zero_grad(set_to_none=True)
        F.softplus(-(x[i] @ head) * obs["y"][i]).mean().backward()
        opt.step()
    return head.detach()


def evaluate(net, obs, w, heads):
    maps = {"early": early(obs, w), "direct": t.direct(w, obs) - 0.5}
    errs = [float((maps["early"] - maps["direct"]).abs().max())]
    assert torch.equal(maps["early"] > 0, maps["direct"] > 0)
    for h, name in enumerate(("frozen", "one", "two")):
        v = heads[h]
        maps[name] = out(net, obs, w, h) @ v[:-1] + v[-1]
        if h:
            alt = out(net, obs, w, h, "direct") @ v[:-1] + v[-1]
            errs.append(float((maps[name] - alt).abs().max()))
            assert torch.equal(alt > 0, maps[name] > 0)
    assert max(errs) < 1e-10
    return maps, max(errs)


def trace(net, raw, k, w, heads, dirty):
    obs = evidence(raw, k, dirty)
    z, state = c.run(net, obs["x"], projected(obs, w, 2), obs["last"], obs["q"])
    score = z[:, -1] @ heads[2][:-1] + heads[2][-1]
    return obs["last"], state, score, early(obs, w)


def edit(net, raw, k, w, heads):
    a, b, d, f = [trace(net, raw, k, w, heads, m) for m in (True, False, True, False)]
    assert all(
        torch.equal(x, y)
        for p, q in ((a, d), (b, f))
        for x, y in zip(p, q, strict=True)
    )
    record = []
    for i in (2, 3):
        was = (a[i] > 0) == (raw["y"] > 0)
        now = (b[i] > 0) == (raw["y"] > 0)
        record.append([int((~was & now).sum()), int((was & ~now).sum())])
    return {"state": int((a[1] != b[1]).flatten(1).any(1).sum()), "predictions": record}


def experiment(seed):
    g, axis, net, head, z = t.setup(seed)
    x, target = t.general(g, axis)
    plain = r.scores(net, head, x)
    params = {k: t.calibrate(g, TOOLS, k=k) for k in (2, 3)}
    training = joined(
        [
            data(g, k, params[k], torch.arange(4).repeat_interleave(128), z)
            for k in (2, 3)
        ]
    )
    ids = torch.randint(len(training["e"]), (96, 64), generator=g)
    w = t.directtrain(training, ids)
    heads = [fit(net, training, w, h, ids) for h in range(3)]
    rows = {}
    for k in (2, 3):
        obs = data(g, k, params[k], torch.arange(6).repeat_interleave(128), z)
        maps, err = evaluate(net, obs, w, heads)
        rows[str(k)] = {
            "arms": t.metrics(obs, maps),
            "err": err,
            "edits": edit(net, obs, k, w, heads),
        }
    assert torch.equal(r.scores(net, head, x), plain)
    return {
        "seed": seed,
        "general": int(((plain > 0) == (target > 0)).sum()),
        "rows": rows,
    }


def study(seeds=SEEDS):
    torch.set_num_threads(1)
    return [experiment(s) for s in seeds]


if __name__ == "__main__":
    print(json.dumps(study(), sort_keys=True, allow_nan=False))
