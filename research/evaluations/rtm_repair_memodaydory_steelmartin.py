"""Separate normalized state mixtures from mixing unnormalized plausibilities."""

import json

import numpy as np
import rtm_repair_memodaydory_coastkite as h
import rtm_repair_memodaydory_siltlark as s
import torch

g = h.g
SEEDS = range(62601001, 62601003)
ERR = (0.0, 0.10, 0.25, 0.05)
FLIP = np.arange(8) ^ 4


def mix(x, e):
    return (1 - e) * x + e * x[FLIP]


def fit(seed, rng):
    net, pack, init, batches, main = h.foundation(seed, rng)
    x, y = g.archive(rng, 1024)
    ix = torch.tensor(x @ g.CODES)
    labels = torch.tensor(g.ID[y @ g.CODES])
    params = {k: h.learn(net, pack, init, ix, labels, batches, k) for k in h.MODES}
    return (net, pack, params, g.baselines(x, y)), h.check(net, main)


def arms(system, e):
    net, pack, params, base = system
    out = {k: mix(p, e) for k, p in base.items()}
    out["truth"] = mix(g.law(g.SIG), e)
    out["triple_fixed"] = base["triple"]
    soft = (pack[0], mix(pack[1], e), mix(pack[2], e))
    for k, p in params.items():
        for suffix, scale in (h.v.ABLATE if k in h.MODES[:2] else {"": (1, 1)}).items():
            logits = h.logits(net, pack, p, k, scale)
            q = torch.softmax(logits, 1).numpy()
            out[k + suffix] = torch.softmax(h.logits(net, soft, p, k, scale), 1).numpy()
            out[k + "_late" + suffix] = mix(q, e)
            if not suffix:
                out[k + "_raw"] = g.norm(mix(torch.exp(logits).numpy(), e))
                out[k + "_fixed"] = q
    return out


def evaluate(system, rng, e):
    (x, z, _), key = s.panel(rng, s.SIZES[e])
    err = ERR[e]
    observed = x @ g.CODES ^ (4 * (rng.random(len(x)) < err))
    return g.evaluate(z, key, {k: q[observed] for k, q in arms(system, err).items()})


def trial(seed):
    rng = np.random.default_rng(seed)
    system, general = fit(seed, rng)
    return {
        "seed": seed,
        "general": general,
        "env": [evaluate(system, rng, e) for e in range(4)],
    }


def study(seeds=SEEDS):
    torch.set_num_threads(1)
    return [trial(i) for i in seeds]


if __name__ == "__main__":
    print(json.dumps(study(), sort_keys=True, allow_nan=False))
