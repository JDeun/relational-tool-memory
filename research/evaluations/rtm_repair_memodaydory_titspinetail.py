"""TITSPINETAIL. Store posterior masses in Dory's actual delta update."""

import json

import rtm_repair_memodaydory_albatross as a
import rtm_repair_memodaydory_paintedfinch as pf
import torch
from rtm_repair_memodaydory_albatross import D, c, l
from rtm_repair_memodaydory_antwren import GRID
from rtm_repair_memodaydory_model import parallel
from rtm_repair_memodaydory_ruddyduck import encode

SEEDS = range(36701001, 36701013)


def episode(g, u, rng):
    n = len(g)
    row = torch.arange(n)
    f = c.sign((n, 4), rng)
    obs = f[:, :, None] * u + torch.randn((n, 4, 8), generator=rng, dtype=D)
    index = c.uniform((n, 4, 4), rng).argsort(2)[:, :, :2]
    signs = c.sign((n, 4, 2), rng)
    k = torch.randint(4, (n,), generator=rng)
    tags = (3 * signs[:, :, :, None] * a.EYE[index]).reshape(n, 4, 8)
    query = torch.cat((torch.zeros(n, 4, dtype=D), 3 * a.EYE[k]), 1)
    x = torch.cat((obs, tags, query[:, None]), 1)
    truth = f[row[:, None], index[row, k]] * signs[row, k]
    t = truth[row, (g < 0).long()]
    latent = torch.cat((g[:, None], truth, t[:, None]), 1)
    return x, latent


def prior(lam, evidence):
    means = torch.cat((lam[:, None], evidence), 1)
    return ((1 + means[:, None] * GRID[None, :, :3]) / 2).prod(-1)


def transitions(matrix, observed):
    n = len(observed)
    prefix = torch.zeros(n, dtype=torch.long)
    masses = [torch.ones((n, 8), dtype=D)]
    kernel = matrix[encode(GRID)]
    steps = []
    for j in range(4):
        prefix = 2 * prefix + (observed[:, j] > 0).long()
        subtotal = kernel.reshape(8, 2 ** (j + 1), -1).sum(-1)[:, prefix].T
        steps.append(subtotal / masses[-1])
        masses.append(subtotal)
    return torch.stack(steps, 1), torch.stack(masses, 1)


def pack(w, steps):
    n = len(w)
    q = torch.tensor([1.0, 1.0, 0.0], dtype=D).expand(n, 5, 2, 3)
    k = torch.eye(3, dtype=D)[:, None, :].expand(n, 5, 3, 2, 3)
    v = torch.zeros((n, 5, 3, 4, 2), dtype=D)
    v[:, 0, :2] = torch.stack((w, w * GRID[:, 3]), -1).view(n, 4, 2, 2).transpose(1, 2)
    beta = torch.zeros((n, 5, 3, 4), dtype=D)
    beta[:, 0, :2] = 1
    # unit(k) has squared norm 1/(1+eps), shared init scale cancels.
    beta[:, 1:, :2] = (1 - steps.view(n, 4, 4, 2).transpose(2, 3)) * (1 + 1e-6)
    return q, k, v, torch.zeros((n, 5, 4), dtype=D), beta


def read(outputs):
    z, s = outputs.sum(2).unbind(-1)
    assert (z > 0).all()
    return s / z


def direct(w, table):
    mass = w[:, None] * table
    return (mass * GRID[:, 3]).sum(-1) / mass.sum(-1)


def recurrent(w, steps, table):
    inputs = pack(w, steps)
    trace = a.recurrent(*inputs)
    score = read(trace)
    exact = direct(w, table)
    tri = read(parallel(*inputs))
    error = max(float((score - x).abs().max()) for x in (exact, tri))
    assert error < 1e-11
    return trace, score, error


def trial(net, u, axes, rng, edge, mode):
    d, y = pf.controls(512, rng, edge, mode)
    name, _, models = pf.fit(d, y)
    side = c.sign((256,), rng)
    g = side.repeat_interleave(2)
    lam = 0.5 * (
        side * torch.where(c.uniform((256,), rng) < 0.75, 1.0, -1.0)
    ).repeat_interleave(2)
    x, latent = episode(g, u, rng)
    reports = pf.draw(latent, rng, edge, mode)
    steps, table = transitions(models["learned"], reports)
    h = net.layer(net.layer(x, 0), 1)
    evidence = a.decode(h, axes[2])[-1]
    clean = prior(lam, evidence)
    dirty = prior(-lam, evidence)
    old, bad, e1 = recurrent(dirty, steps, table)
    new, good, e2 = recurrent(clean, steps, table)
    for w, ref in ((dirty, old), (clean, new)):
        assert torch.equal(a.recurrent(*pack(w, steps)), ref)
    raw = a.decode(x, axes[0])[-1]
    final = a.decode(a.path(net, x)[-1], axes[5])[-1]

    # Independent reference indexes the full report, no sequential factors.
    def product(matrix, w):
        lk = matrix[encode(GRID)][:, encode(reports)].T
        return (lk * w * GRID[:, 3]).sum(1) / (lk * w).sum(1)

    arms = {k: product(m, clean) for k, m in models.items()}
    arms["direct"] = arms.pop("learned")
    for key, w in (
        ("raw", prior(lam, raw)),
        ("output", prior(lam, final)),
        ("off", prior(lam * 0, evidence)),
        ("inverse", dirty),
    ):
        arms[key] = product(models["learned"], w)
    arms["base"] = final[:, 0]
    score = good[:, -1]
    assert torch.allclose(score, arms["direct"], rtol=0, atol=1e-11)

    def bits(z):
        return (z > 1e-11).reshape(-1, 2)

    counts = {}
    for key, mask in (("all", g != 0), ("pos", g > 0), ("neg", g < 0)):
        counts[key] = {
            k: l.counts(bits(score[mask]), bits(v[mask]), bits(latent[mask, 3]))
            for k, v in arms.items()
        }
    return {
        "selected": name,
        "error": max(e1, e2),
        "changed": int((bits(score) != bits(bad[:, -1])).sum()),
        "counts": counts,
    }


def wiring(seed, edge):
    rng = torch.Generator().manual_seed(seed + 100)
    cfg, weights, _ = a.fixture(seed, rows=1, length=9)
    net = a.Dory(cfg, weights, a.recurrent)
    u = a.vector(rng)
    axes = a.train(net, u, rng)
    x, y = a.context(torch.ones(512, dtype=D), u, rng)
    base = a.original(net, x, axes)
    assert torch.equal(base, a.replace(net, x, axes))
    return {
        "seed": seed,
        "general": int(((base > 0) == (y > 0)).sum()),
        "test": {mode: trial(net, u, axes, rng, edge, mode) for mode in pf.MODES},
    }


def study(seeds=SEEDS):
    wires = [wiring(s, pf.PAIRS[i % 6]) for i, s in enumerate(seeds)]
    test = {}
    for mode in pf.MODES:
        rows = [w["test"][mode] for w in wires]
        metrics = {
            k: l.reduce([x["counts"][k] for x in rows]) for k in ("all", "pos", "neg")
        }
        test[mode] = {
            "changed": sum(x["changed"] for x in rows),
            "error": max(x["error"] for x in rows),
            "metrics": metrics,
            "passed": all(l.wins(z, name) for z in metrics.values() for name in z),
        }
    return {
        "wires": wires,
        "test": test,
        "passed": all(v["passed"] for v in test.values()),
    }


if __name__ == "__main__":
    print(json.dumps(study(), sort_keys=True, allow_nan=False))
