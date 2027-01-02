"""Learn a trust-dependent low-rank correction to frozen contextual reads."""

import json

import rtm_repair_memodaydory_greyhen as r
import torch
import torch.nn.functional as F

D = r.D
SEEDS = range(38901001, 38901005)
BUDGET = (2, 8, 32)
RANK = (0, 1, 2, 4, 8)


def random(g, *size):
    return torch.rand(*size, dtype=D, generator=g)


def history(g):
    true = torch.cat(
        [
            torch.tensor([0.9375, 0.75, 0.5, 0.125], dtype=D)[
                torch.randperm(4, generator=g)
            ]
            for _ in range(2)
        ]
    )
    directions = r.coins(g, 8, 32)
    reports = directions ^ (random(g, 8, 32) >= true[:, None]).long()
    return true, (directions == reports).to(D)


def data(g, axis, true, n):
    env = torch.randint(8, (n,), generator=g)
    s = r.coins(g, n)
    h = s ^ (random(g, n) >= true[env]).long()
    x, _, y = r.streams(
        g, axis, 2 * n, torch.tensor([0.35, 0.85], dtype=D).repeat(n)[:, None, None]
    )
    target = r.label(x, s.repeat_interleave(2), y)
    x[:, -1] = r.question(h.repeat_interleave(2))
    return {"x": x, "s": s, "h": h, "e": env, "y": target}


def posterior(obs, log):
    trust = (1 + log.sum(1)) / (2 + log.shape[1])
    t = trust[obs["e"]]
    return torch.where(obs["h"] == 1, t, 1 - t).repeat_interleave(2)


def read(net, head, linear, obs):
    x = obs["x"].clone()
    states = []
    estimates = []
    for i in (0, 1):
        q = torch.full((len(x),), i)
        x[:, -1] = r.question(q)
        states.append(net.layer(x, 0)[:, -1])
        estimates.append((r.selected(x, q) * linear[q]).sum(1))
    obs["states"] = torch.stack(states, 1)
    obs["direct"] = torch.stack(estimates, 1)
    obs["out"] = net.layer(obs["states"], 1) @ head


def mix(two, p):
    return torch.lerp(two[:, 0], two[:, 1], p.reshape(-1, *([1] * (two.ndim - 2))))


def contracted(net, head, z):
    path = "model.layers.1."
    u = net.norm(z) * net.w[path + "norm.weight"]
    up = net.linear(path + "mixer.up_proj", u)
    axis = head @ net.w[path + "mixer.down_proj.weight"]
    return z @ head + F.relu(up).square() @ axis


def inside(obs, p, params, hard=False):
    if hard:
        p = torch.where((p - 0.5).abs() >= 0.25, (p > 0.5).to(D), p)
    z = obs["states"]
    out = mix(z, p)
    if params is not None:
        a, b = params
        out = out + (4 * p * (1 - p))[:, None] * (((z[:, 1] - z[:, 0]) @ a) @ b)
    return out


def inner(net, head, z):
    return net.layer(z[:, None, :], 1)[:, 0] @ head


def fit(g, net, head, obs, p, rank):
    if rank == 0:
        return None
    a = (r.rand(g, 8, rank) * 0.1).requires_grad_(True)
    b = torch.zeros(rank, 8, dtype=D, requires_grad=True)
    opt = torch.optim.Adam([a, b], lr=0.02)
    for _ in range(40):
        opt.zero_grad(set_to_none=True)
        score = inner(net, head, inside(obs, p, (a, b)))
        loss = F.softplus(-obs["y"] * score).mean() + 0.002 * (
            a.square().sum() + b.square().sum()
        )
        loss.backward()
        opt.step()
    return a.detach(), b.detach()


def choose(g, net, head, cal, val, log):
    scores = []
    for k in RANK:
        params = fit(g, net, head, cal, posterior(cal, log), k)
        for hard in (False, True):
            z = inside(val, posterior(val, log), params, hard)
            score = inner(net, head, z)
            hits = int(((score > 0) == (val["y"] > 0)).sum())
            scores.append((hits, k, hard, params))
    best = max(scores, key=lambda a: a[0])
    return best, [row[0] for row in scores]


def temperature(obs, p, key):
    temps = (0.125, 0.25, 0.5, 1.0, 2.0, 4.0, 8.0, 16.0)

    def loss(t):
        prob = mix((obs[key] * t).sigmoid(), p)
        return float(F.binary_cross_entropy(prob, (obs["y"] > 0).to(D)))

    return min(temps, key=loss)


def summarize(obs, maps):
    hits = {
        name: ((out > 0) == (obs["y"] > 0)).view(-1, 2) for name, out in maps.items()
    }
    ref = hits["memory"]
    result = {}
    for name, x in hits.items():
        gap = (ref.int() - x.int()).sum(1)
        both = ref.all(1).int() - x.all(1).int()
        result[name] = {
            "hit": int(x.sum()),
            "pair": int(x.all(1).sum()),
            "pos": int(x[obs["s"] == 1].sum()),
            "neg": int(x[obs["s"] == 0].sum()),
            "fixed": int((ref & ~x).sum()),
            "lost": int((~ref & x).sum()),
            "by_noise": x.sum(0).tolist(),
            "leave": min(int(gap[obs["e"] != j].sum()) for j in range(8)),
            "leave_pair": min(int(both[obs["e"] != j].sum()) for j in range(8)),
        }
    a = result["memory"]
    passed = all(
        all(a[k] > row[k] for k in ("hit", "pair", "pos", "neg"))
        and min(row["leave"], row["leave_pair"]) > 0
        for name, row in result.items()
        if name != "memory"
    )
    return result, passed


def correction(net, head, obs, log, params, hard):
    dirty = log.clone()
    dirty[0, 0] = 1 - dirty[0, 0]
    states = []
    for i in range(4):
        if i:
            dirty[0, 0] = 1 - dirty[0, 0]
        p = posterior(obs, dirty)
        z = inside(obs, p, params, hard)
        states.append((p, z, inner(net, head, z)))
    assert torch.equal(dirty, log)
    for i in (0, 1):
        assert all(
            torch.equal(a, b) for a, b in zip(states[i], states[i + 2], strict=True)
        )
    a, b = states[:2]
    assert torch.equal(
        a[2][obs["e"].repeat_interleave(2) != 0],
        b[2][obs["e"].repeat_interleave(2) != 0],
    )
    return [
        int((a[1] != b[1]).any(1).sum()),
        int((a[2] != b[2]).sum()),
        int(((a[2] > 0) != (b[2] > 0)).sum()),
    ]


def evaluate(g, net, head, cal, val, test, log):
    (_, rank, hard, params), grid = choose(g, net, head, cal, val, log)
    p = posterior(test, log)
    z = inside(test, p, params, hard)
    memory = inner(net, head, z)
    exact = contracted(net, head, z)
    err = float((exact - memory).abs().max())
    assert err < 1e-10 and torch.equal(memory > 0, exact > 0)
    x = test["x"].clone()
    x[:, -1, 1] = 2 * p - 1
    maps = {
        "memory": memory,
        "exact": exact,
        "interpolate": r.scores(net, head, x),
        "select": mix(test["out"], (p > 0.5).to(D)),
        "untrained": inner(net, head, inside(test, p, None)),
        "ignore": inner(net, head, inside(test, torch.full_like(p, 0.5), params, hard)),
        "reverse": inner(net, head, inside(test, 1 - p, params, hard)),
        "report": mix(test["out"], test["h"].repeat_interleave(2).to(D)),
    }
    temp = {}
    for key in ("direct", "out"):
        temp[key] = temperature(cal, posterior(cal, log), key)
        maps[key] = mix((test[key] * temp[key]).sigmoid(), p) - 0.5
    table, passed = summarize(test, maps)
    return {
        "grid": grid,
        "rank": rank,
        "hard": hard,
        "temps": temp,
        "err": err,
        "arms": table,
        "passed": passed,
        "edits": correction(net, head, test, log, params, hard),
        "single_queries": int(((p - 0.5).abs() >= 0.25).sum()) if hard else 0,
    }


def experiment(seed):
    g, axis, net, head = r.init(seed)
    linear = r.train(g, axis, net, head)
    true, log = history(g)
    batch = [data(g, axis, true, n) for n in (256, 64, 512)]
    for obs in batch:
        read(net, head, linear, obs)
    return {
        "seed": seed,
        "rows": {str(n): evaluate(g, net, head, *batch, log[:, :n]) for n in BUDGET},
    }


def study(seeds=SEEDS):
    torch.set_num_threads(1)
    return [experiment(s) for s in seeds]


if __name__ == "__main__":
    print(json.dumps(study(), sort_keys=True, allow_nan=False))
