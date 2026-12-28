"""Terminal 8-token circuit. No reusable recurrent state is returned."""

import json
import math

import numpy as np
import rtm_repair_memodaydory_ochretanager as o
import torch

r, t = o.r, o.t
b, l, w, m = t.b, t.l, t.late.w, t.late.m
SEEDS = range(99301001, 99301004)


def terminal(inputs, r, external=False, trace=False):
    q, k, v, g, beta = inputs
    if q.shape[1] != 8:
        raise ValueError("Only for eight tokens, no continuation")
    s = q.new_zeros((len(q), 4, 3, 2))
    data = []
    residuals = []
    for i in range(7):
        s = s * g[:, i, :, None, None]
        for j in range(3):
            key = k[:, i, j]
            strength = beta[:, i, j, :, None]
            e = v[:, i, j] - w.project(s, key)
            s = s + w.outer(key, strength * e)
        data.append(w.read(s, q[:, i]))
    a = w.EPS * strength * (1 - strength) * e
    d = m.normal(q[:, 6])
    u = d * m.amplitude(key * r[..., None], key)
    if not external:
        s = s + w.outer(u, a)
    decay = g[:, 7, :, None]
    s = s * decay[..., None]
    u = u * decay
    d = d * decay
    for j in range(3):
        key = k[:, 7, j]
        strength = beta[:, 7, j, :, None]
        e = v[:, 7, j] - w.project(s, key)
        c = l.dot(key, u)
        changed = e - c * a if external else e
        if trace:
            residuals.append(changed)
        extra = l.adjust(changed, a, c, strength, 0.25)
        u = u + key * (extra - strength * c)
        d = d - key * (strength * l.dot(key, d))
        step = strength * e
        if not external:
            step = step + extra * a
        s = s + w.outer(key, step)
    query = q[:, 7]
    out = w.read(s, query)
    if not external:
        out = out - l.dot(query, u) * a / math.sqrt(query.shape[-1])
    data.append(out)
    return torch.stack(data, 1), m.amplitude(u, d).squeeze(-1), residuals


def trial(seed):
    rng = np.random.default_rng(seed)
    sys = t.setup(seed, rng)
    with torch.no_grad():
        return [check(sys, rng, u, v) for u, v in t.PATHS]


def check(sys, rng, u, v):
    base, head, _, net, rho, k, wires = sys
    old, obs = t.history(rng, wires, u)
    prior = b.s.trust(net, k, old, obs)
    dev, bits, event, x, cue, args, plain = t.batch(sys, rng, v)
    first = b.e.likelihood(net, k, event, bits)
    anchor = t.g.reset(prior)
    p = r.priors("group", prior, prior, first, anchor)
    rel = b.vec(rho * (p @ b.f.R))
    logits = plain @ head
    tab = t.tables(k, p, cue.numpy().astype(int))
    y, _, a1, _, d, res = t.late.relay(args, rel, 0.25, trace=True)
    original = m.amplitude(a1, d).squeeze(-1)
    error = []

    def compare(x, y):
        err = float((x - y).abs().max())
        assert err < 1.0e-10
        return err

    def tables(value):
        return (
            b.probs((value * cue).numpy()),
            o.tilt(tab, (rel * cue).numpy(), (value * cue).numpy()),
        )

    ref = tables(original)
    for ext in (False, True):
        out, amp, trace = terminal(args, rel, ext, True)
        pred = t.a.replay(base, x, out) @ head
        assert torch.equal(pred.sign(), logits.sign())
        error.append(
            [
                compare(y, out),
                compare(pred, logits),
                compare(original, amp),
                max(compare(aa, bb) for aa, bb in zip(res, trace, strict=True)),
            ]
        )
        for target, compressed in zip(ref, tables(amp), strict=True):
            j = b.actions(net, event, dev, target)
            assert np.array_equal(j, b.actions(net, event, dev, compressed))
            log = t.z.execute(dev, event, j)
            assert np.array_equal(
                np.sign(b.decode(net, log, target)),
                np.sign(b.decode(net, log, compressed)),
            )
    zero = terminal(args, rel * 0, False, True)[2]
    changed = [
        int(((a - bb).abs().amax((-1, -2)) > 1.0e-12).sum())
        for a, bb in zip(res, zero, strict=True)
    ]
    fixed = t.z.execute(dev, event, b.actions(net, event, dev, ref[1]))

    def amend(evidence):
        pi = b.s.trust(net, k, old, evidence)
        pr = r.priors("group", pi, pi, first, t.g.reset(pi))
        rr = b.vec(rho * (pr @ b.f.R))
        vals, amp, _ = terminal(args, rr)
        table = o.tilt(
            t.tables(k, pr, cue.numpy().astype(int)),
            (rr * cue).numpy(),
            (amp * cue).numpy(),
        )
        return (
            pr,
            vals.numpy(),
            amp.numpy(),
            table,
            b.decode(net, fixed, table),
            r.settle("group", pi, b.e.likelihood(net, k, fixed, bits), t.g.reset(pi)),
        )

    edit = obs.copy()
    edit[:12] *= -1
    a = amend(obs)
    updated = amend(edit)
    assert all(np.array_equal(i, j) for i, j in zip(a, amend(obs), strict=True))
    assert all(np.array_equal(i, j) for i, j in zip(updated, amend(edit), strict=True))
    return {
        "error": error,
        "changed": changed,
        "edits": int((np.sign(a[4]) != np.sign(updated[4])).sum()),
        "revision": float(abs(a[2] - updated[2]).max()),
    }


def study(seeds=SEEDS):
    torch.set_num_threads(1)
    return [trial(seed) for seed in seeds]


if __name__ == "__main__":
    print(json.dumps(study(), sort_keys=True, allow_nan=False))
