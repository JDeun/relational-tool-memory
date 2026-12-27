"""NIGHTPARROT. Schedule checks, skip safe contrasts and route a hidden query."""

import json

import rtm_repair_memodaydory_barnowl as b
import rtm_repair_memodaydory_bateleur as train
import torch
from rtm_repair_memodaydory_bateleur import D, a, c, l

SEEDS = range(37901001, 37901013)
MODES = ("rank1", "distributed")
BATCH = 64
LENGTH = 8
N = BATCH * LENGTH


def signs(shape, rng, prob):
    return torch.where(c.uniform(shape, rng) < prob, 1.0, -1.0).double()


def world(rng):
    size = (BATCH, LENGTH)
    env = torch.ones(size, dtype=D)
    for t in range(1, LENGTH):
        event = c.uniform((BATCH,), rng)
        new = torch.where(event < 1 / 16, -1.0, 0.0)
        env[:, t] = torch.where(
            (env[:, t - 1] == 1) & (event < 1 / 8), new, env[:, t - 1]
        )
    g = c.sign(size, rng)
    e = signs(size, rng, 0.5 + 0.375 * env)
    h = g * e
    return g, h, e * signs(size, rng, 0.75), e * signs(size, rng, 0.875)


def collect(policy, y, z):
    paid = torch.zeros_like(y)
    for i in range(BATCH):
        path = ()
        for t in range(LENGTH):
            v = int(y[i, t])
            if policy[path, v]:
                paid[i, t] = z[i, t]
            path += ((v, int(paid[i, t])),)
    assert (paid != 0).sum() == 2 * BATCH
    return paid


def posterior(h, y, paid, use_prior=True):
    out = []
    for a0, x, z in zip(h.tolist(), y.tolist(), paid.tolist(), strict=True):
        p = b.d.P
        for val, u, v in zip(a0, x, z, strict=True):
            if not use_prior:
                p = (0, 1, 0)
            p, good, pred, q = b.d.branch(p, int(u), int(v))
            out.append(val * pred * (2 * good - sum(q)) / sum(q))
    return torch.tensor(out, dtype=D).repeat_interleave(2)


def issue(rng, mode, g):
    # C and D are never given to the reader. The common channel is noisy.
    pair = c.sign((2 * N, 2), rng)
    common = pair.mean(1)
    contrast = (pair[:, 0] - pair[:, 1]) / 2
    target = common + g.flatten().repeat_interleave(2) * contrast
    measurement = common + torch.randn(2 * N, generator=rng, dtype=D)
    shared = measurement.sinh() * torch.exp(torch.tensor(-0.5, dtype=D))
    labels = c.sign((512,), rng)
    intent = torch.cat((labels, contrast))
    bits = signs(intent.shape, rng, 0.5 + 0.375 * intent)
    z = torch.randn(len(bits), 2, 8, generator=rng, dtype=D)
    x, y = z.unbind(1)
    if mode == "rank1":
        f = (x @ a.vector(rng)) * (y @ a.vector(rng))
    else:
        rot, _ = torch.linalg.qr(torch.randn(8, 8, dtype=D, generator=rng))
        f = ((x @ rot) * y).sum(1)
    z[:, 1] *= (bits * f.sign())[:, None]
    return z[:512], labels, z[512:], shared, target


def features(net, z):
    return net.layer(net.layer(z, 0), 1)


def model(net, z, labels):
    return {
        key: train.train(x, labels, full)[1]
        for key, x, full in (
            ("hidden", features(net, z), False),
            ("tiny", z, False),
            ("matrix", z, True),
        )
    }


def bounds(k, mu):
    return k.abs() <= 0.75 * mu.abs()


def route(net, z, w, k, mu, skip=True):
    mask = bounds(k, mu) if skip else torch.ones_like(k, dtype=torch.bool)
    out = k.clone()
    h = net.layer(z[mask], 0)
    h[:, 1] *= torch.where(mu[mask, None] < 0, -1.0, 1.0)
    h = net.layer(h, 1)
    out[mask] += mu[mask].abs() * train.score(h, w)
    return mask, h, out


def direct(net, z, w, k, mu):
    # Pull the sign through the two linear maps and read two projections only.
    idx = bounds(k, mu)
    h = net.layer(z[idx], 0)
    scale = torch.ones_like(h[:, :, :1])
    scale[:, 1, 0] = torch.where(mu[idx] < 0, -1.0, 1.0)
    key = "model.layers.1."
    mid = net.norm(h) * net.w[key + "norm.weight"]
    up = net.linear(key + "mixer.up_proj", mid)
    delta = net.linear(key + "mixer.down_proj", (up * scale).relu().square())
    inner = ((h * w).sum(-1) * scale.squeeze(-1) + (delta * w).sum(-1)).prod(-1)
    out = k.clone()
    out[idx] += 0.75 * mu[idx].abs() * inner.tanh()
    return out


def compare(pred, arms, g, target):
    out = {}
    p = (pred > 0).reshape(-1, 2)
    truth = (target > 0).reshape(-1, 2)
    for name, group in (("all", g != 0), ("pos", g > 0), ("neg", g < 0)):
        idx = group.flatten()
        out[name] = {}
        for arm, v in arms.items():
            ref = (v > 0).reshape(-1, 2)
            counts = l.counts(p[idx], ref[idx], truth[idx])
            for key in ("single", "pair"):

                def hits(guess, key=key, idx=idx):
                    ok = guess == truth
                    return (ok.sum(1) if key == "single" else ok.all(1).long()) * idx

                dif = (hits(p) - hits(ref)).reshape(BATCH, LENGTH).sum(1)
                counts[key]["max_episode"] = int(dif.max())
            out[name][arm] = counts
    return out


def pool(rows):
    metrics = {}
    for group in ("all", "pos", "neg"):
        seq = [v["counts"][group] for v in rows]
        out = l.reduce(seq)
        for name, arm in out.items():
            for unit, r in arm.items():
                r["except_episode"] = r["delta"] - max(
                    x[name][unit]["max_episode"] for x in seq
                )
                r["wins"] = r["wins"] and r["except_episode"] > 0
        metrics[group] = out
    return metrics


def trial(net, policy, rng, mode):
    g, h, y, tape = world(rng)
    paid = collect(policy, y, tape)
    periodic = torch.zeros_like(tape)
    periodic[:, 3::4] = tape[:, 3::4]
    mu = posterior(h, y, paid)
    sign = torch.ones_like(h)
    sign[:, 2] = -1
    dirty = posterior(h * sign, y * sign, paid * sign)
    z0, labels, z, k, target = issue(rng, mode, g)
    params = model(net, z0, labels)
    w = params["hidden"]
    original = route(net, z, w, k, dirty)
    clean = route(net, z, w, k, mu)
    for state, expected in ((dirty, original), (mu, clean)):
        assert all(
            torch.equal(arr, ref)
            for arr, ref in zip(route(net, z, w, k, state), expected, strict=True)
        )
    idx, _, pred = clean
    full = route(net, z, w, k, mu, False)[2]
    assert torch.equal(pred > 0, full > 0)
    arms = {
        key: route(net, z, w, k, v)[2]
        for key, v in (
            ("off", posterior(h, y, paid, False)),
            ("inverse", -mu),
            ("current", (0.5 * h * y).flatten().repeat_interleave(2)),
            ("periodic", posterior(h, y, periodic)),
            ("history", (0.75 * h).flatten().repeat_interleave(2)),
        )
    }
    for key, x in (("tiny", z), ("matrix", z), ("output", features(net, z))):
        arms[key] = k + mu * train.score(x, w if key == "output" else params[key])
    arms["direct"] = direct(net, z, w, k, mu)
    arms["common"] = k
    err = float((arms["direct"] - pred).abs().max())
    assert err < 1e-11
    return {
        "counts": compare(pred, arms, g, target),
        "skip": int((~idx).sum()),
        "sign_changes": int(((pred > 0) != (original[2] > 0)).sum()),
        "route_changes": int((idx != original[0]).sum()),
        "peak16": int(idx.reshape(-1, 16).sum(1).max()),
        "full16": int(idx.reshape(-1, 16).any(1).sum()),
        "error": err,
    }


def wire(seed, policy):
    cfg, w, _ = a.fixture(seed, rows=1, length=2)
    net = a.Dory(cfg, w, a.recurrent)
    rng = torch.Generator().manual_seed(seed + 100)
    u = a.vector(rng)
    axes = a.train(net, u, rng)
    gen, _ = a.context(torch.ones(256, dtype=D), u, rng)
    ref = a.original(net, gen, axes)
    test = {mode: trial(net, policy, rng, mode) for mode in MODES}
    assert torch.equal(ref, a.replace(net, gen, axes))
    return {"seed": seed, "test": test}


def study(seeds=SEEDS):
    policy = b.Stop((16, 8)).policy
    wires = [wire(seed, policy) for seed in seeds]
    test = {}
    for mode in MODES:
        rows = [x["test"][mode] for x in wires]
        metrics = pool(rows)
        wins = {
            name: all(l.wins(t, name) for t in metrics.values())
            for name in metrics["all"]
        }
        test[mode] = {
            "metrics": metrics,
            "wins": wins,
            "peak16": max(v["peak16"] for v in rows),
            "error": max(v["error"] for v in rows),
            **{
                key: sum(v[key] for v in rows)
                for key in ("full16", "skip", "route_changes", "sign_changes")
            },
        }
    return {
        "wires": wires,
        "test": test,
        "saving": all(4 * v["skip"] >= 2 * N * len(seeds) for v in test.values()),
        "candidate": all(all(v["wins"].values()) for v in test.values()),
    }


if __name__ == "__main__":
    print(json.dumps(study(), sort_keys=True, allow_nan=False))
