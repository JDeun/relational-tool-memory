"""Prequential trust from each method's own interventional history."""

import json

import numpy as np
import rtm_repair_memodaydory_cloudoriole as m
import torch

a, b, z, l, c, h = m.a, m.b, m.z, m.l, m.c, m.h
SEEDS = range(97101001, 97101005)
N = 24
BLOCKS = 4
PATHS = a.PATHS
ARMS = (
    "live",
    "external",
    "fixed",
    "raw",
    "adapter",
    "sign",
    "oldraw",
    "remove",
    "reverse",
    "output",
)


def advance(weights, rows, hazard=1 / 32):
    for y in rows:
        weights = h.unit(((1 - hazard) * weights + hazard * b.s.a.PRIOR) * y)
    return weights


def batch(system, rng, mode, n=N, length=8):
    base, _head, D, _net, _rho, _k, wires = system
    v, obs = a.draw(rng, n, wires, mode)
    event = a.start(rng, v)
    x, y = l.extended(rng, obs, length)
    trunk = base.layer(x, 0)
    cue = (trunk[:, -1] @ D).sign()
    x = base.layer(trunk, 1)
    args, plain = a.layer_inputs(base, x)
    return v, obs, event, x, y, cue, args, plain


def projection(args, rel, cue, external=False):
    reads, _s, u, _amp, d, _ = m.relay(
        args, rel, 0.25, "external" if external else "internal"
    )
    return reads, m.amplitude(u, d).squeeze(-1) * cue


def decide(weights, name, system, tokens):
    base, head, _D, net, rho, k, _wires = system
    v, obs, event, x, _y, cue, args, plain = tokens
    error = 0.0
    rel = b.vec(rho * (weights @ b.f.R))
    if name in ("raw", "oldraw"):
        table = b.s.table(k, weights)[15 ^ b.f.index(obs)[:, None] ^ np.arange(16)]
    elif name == "adapter":
        table = z.cost.tree(b.s.table(k, weights), cue.numpy())
    elif name == "sign":
        table = b.probs((rel * cue).numpy())
    elif name == "remove":
        table = np.full((len(x), 16), 1 / 16)
    else:
        reads, value = projection(
            args, -rel if name == "reverse" else rel, cue, name == "external"
        )
        output = a.replay(base, x, reads) @ head
        error = float((output - plain @ head).abs().max())
        assert error < 1e-10 and torch.equal(output.sign(), (plain @ head).sign())
        table = b.probs(value.numpy())
    j = event.j if name == "output" else b.actions(net, event, v, table)
    record = z.execute(v, event, j)
    score = b.decode(net, record, table)
    return score, record, error


def compare(v, out, acts, primary, reference="adapter"):
    signs = {k: c.take(x, v.task) >= 0 for k, x in out.items()}
    diff = {
        k: [
            int((acts[k] != acts[primary]).sum()),
            int((signs[k] != signs[primary]).sum()),
        ]
        for k in out
    }
    assert diff["external"] == [0, 0]
    return {"scores": h.grade(v, out, reference), "diff": diff}


def total(blocks):
    return {
        "scores": {
            k: np.sum([row["scores"][k] for row in blocks], axis=0).tolist()
            for k in blocks[0]["scores"]
        },
        "blocks": blocks,
    }


def assess(system, rng, u, mode):
    _base, _head, _D, net, _rho, k, wires = system
    history, g = a.history(rng, wires, u)
    prior = b.s.trust(net, k, history, g)
    weights = dict.fromkeys(ARMS, prior)
    rows = []
    for j in range(BLOCKS):
        tokens = batch(system, rng, mode)
        v, obs = tokens[:2]
        out, acts, errors = {}, {}, []
        for name in ARMS:
            score, rec, err = decide(weights[name], name, system, tokens)
            errors.append(err)
            out[name], acts[name] = score, rec.j
            if name not in ("fixed", "oldraw", "remove"):
                weights[name] = advance(weights[name], b.e.likelihood(net, k, rec, obs))
        row = compare(v, out, acts, "live")
        assert j or row["diff"]["fixed"] == [0, 0]
        assert np.array_equal(weights["live"], weights["external"])
        row.update(error=max(errors), mean=(weights["live"] @ b.f.R).tolist())
        rows.append(row)
    return total(rows)


def trial(seed, run=assess):
    rng = np.random.default_rng(seed)
    system = a.setup(seed, rng)
    with torch.no_grad():
        return [run(system, rng, u, v) for u, v in PATHS]


def study(seeds=SEEDS):
    torch.set_num_threads(1)
    return h.report([trial(seed) for seed in seeds], seeds, "live", N * BLOCKS)


if __name__ == "__main__":
    print(json.dumps(study(), sort_keys=True, allow_nan=False))
