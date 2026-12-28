"""Carry a signed intervention in a changing causal null direction."""

import json

import numpy as np
import rtm_repair_memodaydory_scarletgannet as a
import torch

b, w, z, l, c, h = a.b, a.w, a.z, a.l, a.c, a.h
SEEDS = range(96901001, 96901004)


def normal(q):
    axis = torch.zeros_like(q).scatter_(-1, q.abs().argmin(-1, keepdim=True), 1.0)
    d = axis - l.along(axis, q)
    return d / d.norm(dim=-1, keepdim=True)


def amplitude(u, d):
    n = l.dot(d, d)
    return torch.where(n > 1.0e-24, l.dot(u, d) / n.clamp_min(1.0e-24), 0.0).clamp(
        -0.98, 0.98
    )


def relay(inputs, r, lam, mode="internal", trace=False):
    q, k, v, g, beta = inputs
    assert mode in ("internal", "external")
    internal = mode == "internal"
    s = q.new_zeros((len(q), 4, 3, 2))
    a = u = d = None
    reads = []
    logs = []
    for t in range(q.shape[1]):
        decay = g[:, t, :, None]
        s = s * decay[..., None]
        if t > 2:
            u = u * decay
            d = d * decay
        for j in range(3):
            key = k[:, t, j]
            strength = beta[:, t, j, :, None]
            e = v[:, t, j] - w.project(s, key)
            step = strength * e
            if t == j == 2:
                a = w.EPS * strength * (1 - strength) * e
                u = key * r[..., None]
                d = key
                if internal:
                    step = step + a * r[..., None]
            elif t > 2:
                c = l.dot(key, u)
                residual = e if internal else e - c * a
                extra = l.adjust(residual, a, c, strength, lam)
                if trace:
                    logs.append(residual)
                u = u + key * (extra - strength * c)
                d = d - key * (strength * l.dot(key, d))
                if internal and lam:
                    step = step + extra * a
            s = s + w.outer(key, step)
        query = q[:, t]
        if t >= 2:
            m = amplitude(u, d)
            d = normal(query)
            if internal:
                s = s + w.outer(d * m - u, a)
            u = d * m
        reads.append(w.read(s, query))
    return torch.stack(reads, 1), s, u, a, d, logs


def assess(system, record, g, v, event, obs, rng, length):
    base, head, D, net, rho, k, _wires = system
    x, _y = l.extended(rng, obs, length)
    trunk = base.layer(x, 0)
    cue = (trunk[:, -1] @ D).sign()
    x = base.layer(trunk, 1)
    data, orig = a.layer_inputs(base, x)

    def predict(hist, kind):
        _weights, r = z.memory(net, k, rho, g, hist)
        reads, s, u, amp, d, _ = relay(
            data,
            -r if kind == "reverse" else r,
            0.0 if kind == "linear" else 0.25,
            "external" if kind == "external" else "internal",
        )
        val = amplitude(u, d).squeeze(-1) * cue
        logits = a.replay(base, x, reads) @ head
        return b.probs(val.numpy()), (s, u, amp, d, logits), val

    wt, r = z.memory(net, k, rho, g, record)
    tables = z.reference(wt, obs, cue, r, k)
    _, _, u, amp, _ = l.run(data, r, 1)
    tables["passive"] = b.probs(a.evidence(u, amp, a.unit(data), cue).numpy())
    errors = []
    for name in ("internal", "external", "linear", "reverse"):
        tab, state, val = predict(record, name)
        tables[name] = tab
        errors.append(float((state[-1] - orig @ head).abs().max()))
        assert torch.equal(state[-1].sign(), (orig @ head).sign())
        if name == "internal":
            reference = val
        if name == "external":
            errors.append(float((reference - val).abs().max()))
        if name == "linear":
            errors.append(float((val - cue * r).abs().max()))
    assert max(errors) < 1e-10
    acts, logs, out = z.decisions(net, v, event, tables)

    def flips(x):
        return int(
            ((c.take(x, v.task) >= 0) != (c.take(out["internal"], v.task) >= 0)).sum()
        )

    diff = {
        k: [int((j != acts["internal"]).sum()), flips(out[k])] for k, j in acts.items()
    }
    assert diff["external"] == [0, 0] and diff["linear"] == diff["sign"]
    assert np.array_equal(acts["linear"], acts["sign"])
    assert np.array_equal(
        c.take(out["linear"], v.task) >= 0, c.take(out["sign"], v.task) >= 0
    )
    pos = np.flatnonzero(record.y)[-1]

    def edit(code):
        copy = record.y.copy()
        copy[pos] = code
        tab, state, _ = predict(record._replace(y=copy), "internal")
        value = b.decode(net, logs["internal"], tab)
        ans = c.infer(c.take(value, v.task), *c.query(v, v.task)[1:])
        return [t.numpy().tobytes() for t in state] + [
            value.tobytes(),
            ans.tobytes(),
        ], flips(value)

    old = record.y[pos]
    init, mod, off, reapply, release, restore = [
        edit(code) for code in (old, -old, c.CANCEL, -old, c.CANCEL, old)
    ]
    assert init == restore and mod == reapply and off == release and not init[1]
    return {
        "scores": h.grade(v, out, "remove"),
        "diff": diff,
        "error": max(errors),
        "edits": [mod[1], off[1]],
    }


def trial(seed):
    rng = np.random.default_rng(seed)
    system = a.setup(seed, rng)
    rows = []
    with torch.no_grad():
        for m in (2, 1):
            record, g = a.history(rng, system[-1], 2)
            v, obs = a.draw(rng, 64, system[-1], m)
            event = a.start(rng, v)
            for length in (4, 32):
                rows.append(assess(system, record, g, v, event, obs, rng, length))
    return rows


def study(seeds=SEEDS):
    torch.set_num_threads(1)
    return [trial(seed) for seed in seeds]


if __name__ == "__main__":
    print(json.dumps(study(), sort_keys=True, allow_nan=False))
