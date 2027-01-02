"""Store the shared write or its small increment before the next word."""

import json

import rtm_repair_memodaydory_maplegate as z
import torch

b, w = z.b, z.w
SEEDS = range(95101001, 95101005)


def inputs(system, rng, u, m):
    base, _head, D, net, rho, k, wires = system
    old, g, pre = z.past(rng, wires, u, m)
    history = z.execute(old, pre, pre.j)
    weights, r = z.memory(net, k, rho, g, history)
    v, obs, event = z.future(rng, wires, m, z.N)
    x, y, cue = z.cues(rng, base, D, obs)
    p = w.capture(base, x)
    return net, v, obs, event, weights, r, x, y, cue, p


def transport(p, delta):
    s = p.decay[:, 3, :, None, None] * delta
    for j in range(3):
        key = p.k[:, 3, j]
        s = s - w.outer(key, p.beta[:, 3, j, :, None] * w.project(s, key))
    return s


def variations(p, r):
    def cast(x, dtype):
        return x.to(dtype).double()

    normal = p.normal
    modified = w.write(p, r)
    diff = modified - normal
    for name, typ in (
        ("fp64", torch.float64),
        ("bf16", torch.bfloat16),
        ("fp16", torch.float16),
        ("fp32", torch.float32),
    ):
        a, c = cast(modified, typ), cast(normal, typ)
        yield name, a - c, w.tail(p, a)[0] - w.tail(p, c)[0]
    for name, typ in (("delta32", torch.float32), ("delta16", torch.bfloat16)):
        v = cast(diff, typ)
        yield name, v, transport(p, v)
    g = p.beta[:, 2, 2]
    amp = (w.EPS * g * (1 - g) * r)[..., None] * p.innovation
    v = w.outer(cast(p.k[:, 2, 2], torch.bfloat16), cast(amp, torch.bfloat16))
    yield "factored", v, transport(p, v)


def assess(system, rng, u, m):
    net, v, _obs, event, _weights, r, _x, _y, cue, p = inputs(system, rng, u, m)
    query = cue[..., None] * p.q[:, 3]
    j = z.unit_response(p)
    tables = {}
    zeros = {}
    for name, delta, s in variations(p, r):
        value = z.evidence(s, torch.zeros_like(s), query, j)
        tables[name] = b.probs(value.numpy())
        zeros[name] = int((delta.abs().amax((-2, -1)) == 0).sum())
    act, _logs, out = z.decisions(net, v, event, tables)

    def signs(name):
        return b.c.take(out[name], v.task) >= 0

    diff = {
        k: [
            int((act[k] != act["fp64"]).sum()),
            int((signs(k) != signs("fp64")).sum()),
            zeros[k],
        ]
        for k in act
    }
    return {"scores": b.h.grade(v, out, "fp64"), "diff": diff}


def study(seeds=SEEDS):
    torch.set_num_threads(1)
    return z.h.report([z.trial(seed, assess) for seed in seeds], seeds, "delta32", z.N)


if __name__ == "__main__":
    print(json.dumps(study(), sort_keys=True, allow_nan=False))
