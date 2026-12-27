"""LONGBILL. Learn which historical mechanism to trust on independent checks."""

import json

import rtm_repair_memodaydory_bateleur as b
import torch
from rtm_repair_memodaydory_bateleur import GRID, D, a, c, f, l, pf

SEEDS = range(37701001, 37701013)
VERIFY = 64
TARGET = {"rank1": "tiny", "distributed": "bilinear", "null": "off"}
NAMES = ("off", "tiny", "bilinear", "frozen")


def generate(rng, mode):
    n = b.TRAIN + VERIFY + b.TEST
    z = torch.randn(n, 2, 8, generator=rng, dtype=D)
    g = c.sign((n,), rng)
    if mode == "null":
        return z, g, c.sign((n,), rng)
    if mode == "rank1":
        relation = (z[:, 0] @ a.vector(rng)) * (z[:, 1] @ a.vector(rng))
    else:
        rot, _ = torch.linalg.qr(torch.randn(8, 8, generator=rng, dtype=D))
        relation = ((z[:, 0] @ rot) * z[:, 1]).sum(1)
    return (
        z,
        g,
        g * relation.sign() * torch.where(c.uniform((n,), rng) < 0.875, 1.0, -1.0),
    )


def select(scores, check):
    logp = ((1 + scores[:VERIFY] * check[:, None]) / 2).log().sum(0)
    weights = logp.softmax(0)
    best = int(logp.argmax())
    q = scores[VERIFY:]
    controls = dict(zip(NAMES, q.T, strict=True))
    controls["hard"] = q[:, best]
    controls["direct"] = q @ weights
    return NAMES[best], weights, controls


def compare(controls, r, g, obs, table, steps, target):
    def prior(v):
        return f.t.prior((r * v).repeat_interleave(2), obs)

    scores = {k: f.t.direct(prior(v), table)[:, -1] for k, v in controls.items()}
    state = f.execute(f.tiny(prior(controls["direct"]), steps), D).squeeze(-1)[:, -1]
    pred = (state * GRID[:, 3]).sum(-1) / state.sum(-1)
    assert torch.allclose(pred, scores["direct"], atol=1e-12, rtol=0)

    def bits(y):
        return (y > 1e-12).reshape(-1, 2)

    return {
        name: {
            k: l.counts(bits(pred[mask]), bits(v[mask]), bits(target[mask]))
            for k, v in scores.items()
        }
        for name, mask in (("all", g != 0), ("pos", g > 0), ("neg", g < 0))
    }


def trial(net, rng, edge, mode):
    mat = pf.fit(*pf.controls(512, rng, edge, "mixed"))[2]["learned"]
    z, g, r = generate(rng, mode)
    proposals = b.infer(net, z, g[: b.TRAIN] * r[: b.TRAIN])
    proposals["off"] = torch.zeros_like(proposals["tiny"])
    scores = torch.stack([proposals[n] for n in NAMES], 1)
    start = b.TRAIN + VERIFY
    name, weights, controls = select(scores, g[b.TRAIN : start] * r[b.TRAIN : start])
    g = g[start:].repeat_interleave(2)
    r = r[start:]
    signs = c.sign((len(g), 2), rng)
    target = signs[torch.arange(len(g)), (g < 0).long()]
    latent = torch.cat((g[:, None], signs, target[:, None]), 1)
    obs = (signs + torch.randn(signs.shape, generator=rng, dtype=D)).tanh()
    steps, table = f.t.transitions(mat, pf.draw(latent, rng, edge, "mixed"))
    out = {
        "name": name,
        "weights": weights.tolist(),
        "normal": compare(controls, r, g, obs, table, steps, target),
    }
    if mode != "null":
        out["shift"] = compare(controls, -r, g, obs, table, steps, target)
    return out


def wire(seed, edge):
    cfg, w, _ = a.fixture(seed, rows=1, length=2)
    net = a.Dory(cfg, w, a.recurrent)
    rng = torch.Generator().manual_seed(seed + 100)
    return {"seed": seed, "test": {m: trial(net, rng, edge, m) for m in TARGET}}


def study(seeds=SEEDS):
    wires = [wire(seed, pf.PAIRS[i % 6]) for i, seed in enumerate(seeds)]
    test = {}
    for mode, truth in TARGET.items():
        rows = [w["test"][mode] for w in wires]
        counts = {n: sum(v["name"] == n for v in rows) for n in NAMES}
        out = {"chosen": counts, "found": counts[truth] >= 10}
        for key in ("normal",) if mode == "null" else ("normal", "shift"):
            metrics = {
                k: l.reduce([v[key][k] for v in rows]) for k in ("all", "pos", "neg")
            }
            out[key] = {
                "metrics": metrics,
                "wins": {
                    k: all(l.wins(m, k) for m in metrics.values())
                    for k in metrics["all"]
                },
            }
        test[mode] = out
    return {
        "wires": wires,
        "test": test,
        "found": all(v["found"] for v in test.values()),
        "benefit": all(test[k]["normal"]["wins"]["off"] for k in b.MODES),
        "robust": all(test[k]["shift"]["wins"]["off"] for k in b.MODES),
        "neutral": all(
            x["delta"] >= 0
            for m in test["null"]["normal"]["metrics"].values()
            for x in m["off"].values()
        ),
        "candidate": all(all(v["normal"]["wins"].values()) for v in test.values()),
    }


if __name__ == "__main__":
    print(json.dumps(study(), sort_keys=True, allow_nan=False))
