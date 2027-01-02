"""Learn a source mask from interventions and test irrelevant perturbations."""

import json
from random import Random

import torch
import torch.nn.functional as F
from rtm_repair_memodaydory_cranehawk import D, e, expand, make, n, r

SEEDS = range(45501001, 45501004)


def pretrain(g, rng, net, w, tied=True):
    sample = make(g, rng, 512, True)
    x, truth = sample["x"], sample["y"]
    theta = torch.stack([a.mean(0) for a in net.w[n.K].split(n.WIDTH)])
    net.w[n.K] = expand(theta).clone()
    params = [
        v
        for k, v in net.w.items()
        if k.startswith(tuple(f"model.layers.{j}." for j in range(3))) and k != n.K
    ] + [w, theta if tied else net.w[n.K]]
    for v in params:
        v.requires_grad_(True)
    opt = torch.optim.Adam(params, lr=0.015)
    for _ in range(320):
        ids = torch.randint(len(x), (64,), generator=g)
        opt.zero_grad(set_to_none=True)
        if tied:
            net.w[n.K] = expand(theta)
        scores = net.layer(e.hidden(net, x[ids]), 2)[:, -1] @ w
        loss = F.softplus(-scores * truth[ids]).mean()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(params, 1.0)
        opt.step()
    opt.zero_grad(set_to_none=True)
    for v in params:
        v.requires_grad_(False)
    if tied:
        net.w[n.K] = expand(theta)
    return x, truth


def group(x):
    return x[:, -1, :2].argmax(1)


def oracle(x):
    return (x[torch.arange(len(x)), 3 * group(x), 2] - x[:, -1, 2]).sign()


def change(x, slot):
    z = x.clone()
    z[:, slot, 2] *= -1
    return z


def learn(x, y):
    counts = []
    mapping = []
    for g in (0, 1):
        ids = torch.where(group(x) == g)[0][:8]
        assert len(ids) == 8
        hits = [int((oracle(change(x[ids], i)) != y[ids]).sum()) for i in range(6)]
        counts.append(hits)
        mapping.append(hits.index(max(hits)) if max(hits) else -1)
    return mapping, counts


def source(x, mapping):
    return group(x).new_tensor(mapping)[group(x)]


def mask(x, mapping):
    idx = source(x, mapping)
    visible = (idx[:, None] == torch.arange(6)[None, :]) | (idx[:, None] < 0)
    z = x.clone()
    z[:, :6, 2] *= visible.to(D)
    return z


def hidden(net, x, depth):
    for i in range(depth):
        x = net.layer(x, i)
    h = x[:, -1]
    return torch.cat((h, h.new_ones(len(h), 1)), 1)


def fit(net, x, y, mapping, depth):
    a = hidden(net, mask(x, mapping), depth)
    return torch.linalg.solve(a.T @ a + 0.01 * torch.eye(9, dtype=D), a.T @ y)


def read(net, head, x, mapping, arms):
    z = mask(x, mapping)
    ids = source(x, mapping)
    base = (net.layer(e.hidden(net, x), 2)[:, -1] @ head).sign()
    direct = (x[torch.arange(len(x)), ids, 2] - x[:, -1, 2]).sign()
    out = {
        "base": base,
        "masked": (net.layer(e.hidden(net, z), 2)[:, -1] @ head).sign(),
        "direct": torch.where(ids < 0, base, direct),
    }
    for depth, v in enumerate(arms, 1):
        out["depth" + str(depth)] = (hidden(net, z, depth) @ v).sign()
    return out


def experiment(seed):
    rng = Random(seed)
    g, _, net, head = r.init(seed)
    x, y = pretrain(g, rng, net, head)
    assert torch.equal(y, oracle(x))
    mapping, counts = learn(x, y)
    arms = [fit(net, x, y, mapping, j) for j in (1, 2)]
    data = make(g, rng, 128, True)
    test = data["x"]
    truth = data["y"]
    assert torch.equal(truth, oracle(test))
    out = read(net, head, test, mapping, arms)
    probes = [change(test, i) for i in (0, 3)]
    alt = [read(net, head, z, mapping, arms) for z in probes]
    stats = {}
    for k, pred in out.items():
        ok = pred == truth
        ref = out["base"] == truth
        rows = []
        for a, z in enumerate(probes):
            counter = oracle(z)
            changed = counter != truth
            irrelevant = group(test) != a
            assert not bool((irrelevant & changed).any())
            q = alt[a][k]
            rows.append(
                {
                    "spurious": int(((q != pred) & irrelevant).sum()),
                    "targets": int(changed.sum()),
                    "both": int((changed & ok & (q == counter)).sum()),
                    "stable": int(((~changed) & (q == pred)).sum()),
                    "total": int((q == counter).sum()),
                }
            )
        stats[k] = {
            "groups": ok.view(-1, 2).sum(0).tolist(),
            "fix": int((ok & ~ref).sum()),
            "lost": int((~ok & ref).sum()),
            "rows": rows,
        }
    return {
        "seed": seed,
        "counts": counts,
        "mapping": mapping,
        "interventions": 96,
        "n": len(truth),
        "arms": stats,
    }


def study(seeds=SEEDS):
    torch.set_num_threads(1)
    return [experiment(seed) for seed in seeds]


if __name__ == "__main__":
    print(json.dumps(study(), sort_keys=True, allow_nan=False))
