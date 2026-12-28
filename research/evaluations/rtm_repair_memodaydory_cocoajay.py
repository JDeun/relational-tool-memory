"""Stratified pre- and post-intervention accuracy, never showing the strata to the policy."""

import json

import numpy as np
import rtm_repair_memodaydory_rubyplover as e
import torch

gen, b, z, learn, fit = e.gen, e.b, e.z, e.learn, e.fit
SEEDS = range(105901001, 105901005)
ARMS = ("memory", "conflict", "impact", "raw", "adapter", "remove")


def label(mode, i):
    if mode >= 22:
        return ("independent", "weak", "two")[mode - 22]
    return ("same", "switch", "switch", "return")[i]


def audit(system, rng, u, v, params):
    net, rho, k, wires = system[3:]
    old, obs = gen.history(rng, wires, u)
    p = gen.prior(net, k, old, obs)
    st = dict.fromkeys(ARMS, p)
    pair = params["pair"]
    out = []
    for i, mode in enumerate([u, v, v, u]):
        tokens = gen.batch(system, rng, mode)
        dev, obs, event = tokens[:3]
        pre = fit.memory.prefix(tokens[5])
        first = gen.evidence(net, k, event, obs)
        q = b.e.posterior(net, event)[1]
        actions = {}
        row = {}
        for name in ARMS:
            w, _ = learn.rates.scan(st[name], p, first, pair)
            tab, _ = e.channel(system, tokens, w, name, params, pre)
            if name == "memory":
                sig = learn.route.signals(
                    w, rho, tokens[4].numpy(), q, b.t.target(net, dev.task)
                )
                skip = int((~learn.route.choose(pre[0], sig, params["key"])[0]).sum())
                conflict = int(((sig[0] * sig[1]).sum(1).round(12) <= 0.0).sum())
            actions[name] = e.choose(net, event, dev, tab)
            rec = z.execute(dev, event, actions[name])
            _, st[name] = learn.rates.scan(
                st[name], p, gen.evidence(net, k, rec, obs), pair
            )
            row[name] = gen.grade(dev, b.decode(net, event, tab)) + gen.grade(
                dev, b.decode(net, rec, tab)
            )
        changes = int((actions["memory"] != actions["raw"]).sum())
        out.append([label(mode, i), row, [skip, conflict, changes]])
    return out


def trial(seed):
    rng = np.random.default_rng(seed)
    system = gen.setup(seed, rng)
    with torch.no_grad():
        params = learn.calibrate(system, rng)
        return [v for u, w in gen.PATHS for v in audit(system, rng, u, w, params)]


def study(seeds=SEEDS):
    torch.set_num_threads(1)
    return [trial(seed) for seed in seeds]


if __name__ == "__main__":
    print(json.dumps(study(), sort_keys=True, allow_nan=False))
