"""External validity check across mixed laws and a latent change point."""

import json

import numpy as np
import rtm_repair_memodaydory_sageavocet as g
import torch

o, a, b, h, f = g.o, g.a, g.b, g.h, g.f
SEEDS = range(97901001, 97901005)
PATHS = (
    (0, 2),
    (2, 0),
    (1, 0),
    (0, 1),
    (2, 1),
    (1, 2),
    (3, 4),
    (4, 5),
    (5, 3),
    (0, 6),
    (2, 7),
    (3, 1),
)
ARMS = (*g.ARMS, "reverse", "output")


def sequence(u, m):
    return u, u, u, m, m, u


def assess(system, rng, u, m):
    _base, _head, _D, net, _rho, k, wires = system
    old, obs = a.history(rng, wires, u)
    prior = b.s.trust(net, k, old, obs)
    anchor = g.reset(prior)
    st = dict.fromkeys(ARMS, prior)
    st["once"] = f.hypotheses(prior).sum(0)
    blocks = []
    for mode in sequence(u, m):
        tokens = o.batch(system, rng, mode, 16)
        out, acts = {}, {}
        for name in ARMS:
            val, record, _ = o.decide(st[name], name, system, tokens)
            out[name], acts[name] = val, record.j
            if name in ("fixed", "remove"):
                continue
            rows = b.e.likelihood(net, k, record, tokens[1])
            if name == "live":
                st[name] = o.advance(st[name], rows)
            elif name == "once":
                st[name] = o.advance(st[name], rows, 0.0)
            else:
                st[name] = g.update(st[name], rows, anchor)
        blocks.append(o.compare(tokens[0], out, acts, "returning"))
        assert np.array_equal(st["returning"], st["external"])
    return o.total(blocks)


def trial(seed):
    rng = np.random.default_rng(seed)
    system = a.setup(seed, rng)
    with torch.no_grad():
        return [assess(system, rng, u, m) for u, m in PATHS]


def study(seeds=SEEDS):
    torch.set_num_threads(1)
    return h.report([trial(seed) for seed in seeds], seeds, "returning", 96)


if __name__ == "__main__":
    print(json.dumps(study(), sort_keys=True, allow_nan=False))
