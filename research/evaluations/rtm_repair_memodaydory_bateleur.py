"""BATELEUR. Can two learned directions decide when device history is reliable?"""

import json

import rtm_repair_memodaydory_forestrobin as f
import torch
from rtm_repair_memodaydory_titspinetail import GRID, D, a, c, l, pf

SEEDS = range(37501001, 37501013)
MODES = ("rank1", "distributed")
TRAIN = 512
TEST = 256


def score(z, p):
    x, y = z.unbind(1)
    if p.shape[0] == 2:
        v = (x @ p[0]) * (y @ p[1])
    else:
        v = ((x @ p) * y).sum(1)
    return 0.75 * v.tanh()


def initial(z, target, full):
    x, y = z.unbind(1)
    m = (x * target[:, None]).T @ y / len(z)
    if full:
        return m
    left, _, right = torch.linalg.svd(m)
    return torch.stack((left[:, 0], right[0]))


def train(z, target, full=False):
    start = initial(z, target, full)
    p = start.clone().requires_grad_()
    opt = torch.optim.Adam([p], lr=0.05, foreach=False)
    for _ in range(80):
        opt.zero_grad()
        loss = -((1 + target * score(z, p)) / 2).log().mean()
        loss.backward()
        opt.step()
    return start, p.detach()


def cues(rng, mode):
    n = TRAIN + TEST
    z = torch.randn(n, 2, 8, generator=rng, dtype=D)
    if mode == "rank1":
        u, v = a.vector(rng), a.vector(rng)
        orient = ((z[:, 0] @ u) * (z[:, 1] @ v)).sign()
    else:
        rot, _ = torch.linalg.qr(torch.randn(8, 8, generator=rng, dtype=D))
        orient = ((z[:, 0] @ rot) * z[:, 1]).sum(1).sign()
    g = c.sign((n,), rng)
    history = g * orient * torch.where(c.uniform((n,), rng) < 0.875, 1.0, -1.0)
    return z, orient, g, history


def infer(net, z, labels):
    h = net.layer(net.layer(z, 0), 1)
    result = {}
    for name, x, full in (
        ("tiny", z, False),
        ("frozen", h, False),
        ("bilinear", z, True),
    ):
        p0, p = train(x[:TRAIN], labels, full)
        result[name] = score(x[TRAIN:], p)
        if name == "tiny":
            result["initial"] = score(x[TRAIN:], p0)
    return result


def trial(net, rng, mode, edge):
    mat = pf.fit(*pf.controls(512, rng, edge, "mixed"))[2]["learned"]
    z, truth, g, r = cues(rng, mode)
    trust = infer(net, z, (g * r)[:TRAIN])
    hit = {k: int(((v > 0) == (truth[TRAIN:] > 0)).sum()) for k, v in trust.items()}
    r = r[TRAIN:]
    g = g[TRAIN:].repeat_interleave(2)
    signs = c.sign((len(g), 2), rng)
    target = signs[torch.arange(len(g)), (g < 0).long()]
    latent = torch.cat((g[:, None], signs, target[:, None]), 1)
    tape = pf.draw(latent, rng, edge, "mixed")
    obs = signs + torch.randn(signs.shape, generator=rng, dtype=D)
    steps, table = f.t.transitions(mat, tape)

    def make(direction):
        return f.t.prior(direction.repeat_interleave(2), obs.tanh())

    def memory(w):
        return f.execute(f.tiny(w, steps), D).squeeze(-1)

    direction = r * trust["tiny"]
    clean, dirty = make(direction), make(-direction)
    old, new = memory(dirty), memory(clean)
    assert torch.equal(old, memory(dirty)) and torch.equal(new, memory(clean))

    def vote(mass):
        return (mass * GRID[:, 3]).sum(-1) / mass.sum(-1)

    def bits(y):
        return (y > 1e-12).view(-1, 2)

    prediction = vote(new[:, -1])
    dirs = {k: r * v for k, v in trust.items()}
    dirs["direct"] = dirs.pop("tiny")
    dirs.update({"off": r * 0, "always": r * 0.75, "reverse": -direction})
    likelihood = mat[f.t.encode(GRID)][:, f.t.encode(tape)].T
    assert torch.equal(likelihood, table[:, -1])
    controls = {k: vote(make(v) * likelihood) for k, v in dirs.items()}
    assert torch.allclose(prediction, controls["direct"], rtol=0, atol=1e-12)
    counts = {}
    for name, mask in (("all", g != 0), ("pos", g > 0), ("neg", g < 0)):
        counts[name] = {
            k: l.counts(bits(prediction[mask]), bits(v[mask]), bits(target[mask]))
            for k, v in controls.items()
        }
    return {
        "hit": hit,
        "counts": counts,
        "edited": int((bits(prediction) != bits(vote(old[:, -1]))).sum()),
    }


def wire(seed, edge):
    cfg, w, _ = a.fixture(seed, rows=1, length=2)
    net = a.Dory(cfg, w, a.recurrent)
    rng = torch.Generator().manual_seed(seed + 100)
    return {"seed": seed, "test": {m: trial(net, rng, m, edge) for m in MODES}}


def study(seeds=SEEDS):
    wires = [wire(s, pf.PAIRS[i % 6]) for i, s in enumerate(seeds)]
    test = {}
    for m in MODES:
        rows = [w["test"][m] for w in wires]
        metrics = {
            k: l.reduce([t["counts"][k] for t in rows]) for k in ("all", "pos", "neg")
        }
        hits = {k: sum(t["hit"][k] for t in rows) for k in rows[0]["hit"]}
        wins = {k: all(l.wins(v, k) for v in metrics.values()) for k in metrics["all"]}
        test[m] = {
            "metrics": metrics,
            "hits": hits,
            "wins": wins,
            "edited": sum(t["edited"] for t in rows),
        }
    return {
        "wires": wires,
        "test": test,
        "replace": all(
            z["wins"]["frozen"] and z["wins"]["bilinear"] for z in test.values()
        ),
        "candidate": all(all(z["wins"].values()) for z in test.values()),
    }


if __name__ == "__main__":
    print(json.dumps(study(), sort_keys=True, allow_nan=False))
