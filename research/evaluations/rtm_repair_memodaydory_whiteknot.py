"""Trigger a verification bonus only on disagreement of the top two legal actions."""

import json

import numpy as np
import rtm_repair_memodaydory_forestavocet as e
import torch

gen, learn, b, z, route = e.gen, e.learn, e.b, e.z, e.route
SEEDS = range(109501001, 109501005)
ARMS = (
    "memory",
    "external",
    "raw",
    "adapter",
    "matched",
    "no_feedback",
    "remove",
    "top",
    "plain",
    "raw_bonus",
    "adapter_bonus",
    "raw_top",
)


def reduction(joint, reply):
    n = len(joint)
    current = joint.sum(1)
    mass = (reply.reshape(n, 24, 96) @ joint).reshape(n, 8, 3, -1)
    prob = mass.sum(3, keepdims=True)
    cond = np.divide(mass, prob, out=np.zeros_like(mass), where=prob > 0)
    a = ((cond - current[:, None, None]) ** 2 * prob).sum((2, 3))
    b = (mass * cond).sum((2, 3)) - (current**2).sum(1, keepdims=True)
    assert np.max(abs(a - b)) < 1.0e-10
    return a


def all_laws(net, k, dev, event, p, bits, tab):
    q = b.e.posterior(net, event)[1]
    law = (k[gen.f.index(bits)] @ gen.P.T)[:, gen.d.U]
    joint = q[:, :, None] * law * p[:, None, :]
    joint /= joint.sum((1, 2), keepdims=True)
    gain = reduction(joint, b.t.possible(net, event))
    post = gen.d.norm(q * tab[:, gen.d.U])
    u = gen.d0.util.contraction(post, dev.task, net, event, False)[0]
    return b.t.choose(event, u + 0.05 * gain)


def verify(net, k, dev, event, p, bits, density, j):
    q = b.e.posterior(net, event)[1]
    laws = k[gen.f.index(bits)] @ gen.P.T
    prob = p * ((q[:, None] @ laws[:, gen.d.U])[:, 0])
    ids = np.argsort(-prob.round(13), axis=1, kind="stable")[:, :2]
    post = []
    acts = []
    for col in ids.T:
        tab = laws[np.arange(len(p)), :, col]
        h = gen.d.norm(q * tab[:, gen.d.U])
        post.append(h)
        acts.append(
            b.t.choose(
                event, gen.d0.util.contraction(h, dev.task, net, event, False)[0]
            )
        )
    diff = acts[0] != acts[1]
    out = j.copy()
    if diff.any():
        sub = event._replace(i=event.i[diff], due=event.due[diff])
        t = b.t.possible(net, sub)
        tv = 0.5 * abs(t @ (post[0] - post[1])[diff, None, :, None]).sum(2)[:, :, 0]
        pooled = gen.d.norm(q[diff] * density[diff][:, gen.d.U])
        u = gen.d0.util.contraction(pooled, dev.task[diff], net, sub, False)[0]
        out[diff] = b.t.choose(sub, u + 0.05 * tv)
    return out, diff


def block(system, tokens, st, p, anchor, params, arms, primary):
    dev, obs, event = tokens[:3]
    net, _, k = system[3:6]
    first = gen.evidence(net, k, event, obs)
    pre = gen.fit.memory.prefix(tokens[5])
    acts, answers, errors = {}, {}, []
    for name in arms:
        weights = e.scan(st[name], first, name, params)[0]
        base = {
            "top": "external",
            "plain": "external",
            "raw_top": "raw",
            "raw_bonus": "raw",
            "adapter_bonus": "adapter",
        }.get(name, name)
        j, live, tab, err = e.act(system, tokens, weights, base, pre)
        errors.append(err)
        bits = obs if base in ("raw", "matched") else tokens[4].numpy()
        if name in ("top", "raw_top"):
            j, _ = verify(net, k, dev, event, weights, bits, tab, j)
        elif name in ("memory", "external", "matched", "raw_bonus", "adapter_bonus"):
            j = all_laws(net, k, dev, event, weights, bits, tab)
        rec = z.execute(dev, event, j)
        acts[name] = j
        answers[name] = e.finish(net, rec, live, tokens[5], tab)
        st[name] = e.scan(st[name], gen.evidence(net, k, rec, obs), name, params)[1]
    assert np.array_equal(st[primary], st["external"]) and np.array_equal(
        acts[primary], acts["external"]
    )
    assert np.array_equal(answers[primary], answers["external"])
    return e.grade(dev, answers, acts, primary, max(errors))


def study(seeds=SEEDS):
    torch.set_num_threads(1)
    return e.d.report(
        [e.trial(seed, arms=ARMS, executor=block) for seed in seeds], seeds, ARMS
    )


if __name__ == "__main__":
    print(json.dumps(study(), sort_keys=True, allow_nan=False))
