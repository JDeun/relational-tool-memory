"""Ambiguous source identities: soft writes and exact direct enumeration."""

import json
import math

import rtm_repair_memodaydory_whitestork as a
import torch
from rtm_repair_memodaydory_whitestork import D, r, y

SEEDS = range(39501001, 39501005)


def statistics(x):
    reports = x[:, :3, 2:]
    s = x[:, :3, 1] > 0
    stats = []
    for k in (0, 1):
        v = reports[s == k]
        m = v.mean(0)
        z = v - m
        c = z.T @ z / len(z) + torch.eye(6, dtype=D) * 1e-6
        stats.append((m, torch.linalg.inv(c), torch.logdet(c)))
    return stats


def logratio(stats, v):
    def logdensity(m, inv, logdet):
        u = v - m
        return -0.5 * (((u @ inv) * u).sum(-1) + logdet)

    lo, hi = [logdensity(*row) for row in stats]
    return hi - lo


def chances(logits):
    return (logits[:, 0] - logits[:, 1]).sigmoid(), logits[:, 2].sigmoid()


def update(z, u, v):
    a0 = torch.lerp(z[:, 0, 0], z[:, 1, 0], u)
    a1 = torch.lerp(z[:, 1, 1], z[:, 0, 1], u)
    return torch.stack(
        (torch.lerp(a0, z[:, 2, 0], 1 - v), torch.lerp(a1, z[:, 2, 1], v)), 1
    )


def exact(z, u, v, p):
    result = torch.zeros_like(u)
    for i, w in enumerate((1 - u, u)):
        for j, t in enumerate((1 - v, v)):
            s0 = z[:, 2 if j == 0 else i, 0]
            s1 = z[:, 2 if j == 1 else 1 - i, 1]
            result = result + w * t * ((1 - p) * s0 + p * s1)
    return result


def prediction(obs, stats, rate, w, temp, p):
    x = obs["x"]
    tags = x[:, :3, 1] * math.log((1 - rate) / rate)
    context = logratio(stats, x[:, :3, 2:])
    z = torch.stack(
        [a.closed(w, x[:, j : j + 1, 2:].expand(-1, 2, -1)) for j in range(3)], 1
    )
    z = (z * temp).sigmoid()
    u, v = chances(tags + context)
    maps = {}
    for k, ab in (
        ("memory", (u, v)),
        ("tags", chances(tags)),
        ("context", chances(context)),
        ("hard", ((u > 0.5).to(D), (v > 0.5).to(D))),
    ):
        maps[k] = y.mix(update(z, *ab), p) - 0.5
    maps["exact"] = exact(z, u, v, p) - 0.5
    return maps, u, v


def evaluate(g, axis, net, head, true, log, stats, model, temps, rate):
    obs = a.observe(g, axis, true, 512, True)
    p = y.posterior(obs, log)
    w = model[0]
    clean = obs["x"]
    noisy = clean.clone()
    noisy[:, :3, 1] *= 1 - 2 * (y.random(g, len(clean), 3) < rate).long()
    obs["x"] = noisy
    maps, u, v = prediction(obs, stats, rate, w, temps["native"], p)
    y.read(net, head, model[1], obs)
    maps["reader"] = y.mix((obs["out"] * temps["out"]).sigmoid(), p) - 0.5
    err = float((maps["memory"] - maps["exact"]).abs().max())
    flips = int(((maps["memory"] > 0) != (maps["exact"] > 0)).sum())
    assert err < 1e-11
    arms, passed = y.summarize(obs, maps)
    clean_scores = y.mix((a.scan(w, clean) * temps["native"]).sigmoid(), p)
    return {
        "arms": arms,
        "passed": passed,
        "clean": int(((clean_scores > 0.5) == (obs["y"] > 0)).sum()),
        "order": int(((u > 0.5) == (clean[:, 0, 1] > 0)).sum()),
        "address": int(((v > 0.5) == (clean[:, 2, 1] > 0)).sum()),
        "err": err,
        "flips": flips,
    }


def experiment(seed):
    g, axis, net, head = r.init(seed)
    copy = torch.Generator().set_state(g.get_state())
    train, _, _ = a.reports(copy, axis, 2048, True)
    stats = statistics(train)
    model, _ = a.pretrain(g, axis, net, head, True)
    true, log = y.history(g)
    cal = a.observe(g, axis, true, 256, True)
    a.attach(net, head, model, cal)
    temps = {k: y.temperature(cal, y.posterior(cal, log), k) for k in ("out", "native")}
    return {
        "seed": seed,
        "rows": {
            str(t): evaluate(g, axis, net, head, true, log, stats, model, temps, t)
            for t in (0.125, 0.375, 0.5)
        },
    }


def study(seeds=SEEDS):
    torch.set_num_threads(1)
    return [experiment(s) for s in seeds]


if __name__ == "__main__":
    print(json.dumps(study(), sort_keys=True, allow_nan=False))
