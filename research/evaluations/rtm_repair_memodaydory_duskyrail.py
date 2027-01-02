"""Use separate lookup and write keys, then read the decision from the update."""

import json

import numpy as np
import rtm_repair_memodaydory_quartztern as fast
import torch

g, b, z, key, model, layer = fast.g, fast.b, fast.z, fast.key, fast.model, fast.layer
c, w = g.c, layer.w
SEEDS = range(115301001, 115301005)


def geometry(q, delta):
    a, d, r = layer.frame(q)
    rows, i, j = a[0], a[2], d[2]
    l = delta.abs().argmax(1)
    value = delta[rows, l]
    small = value.abs() < 1.0e-6
    l = torch.where(small, 0, l)
    return rows, i, j, r, l, small, torch.where(small, 1.0, value)


def write(s, q, k, delta, code):
    u = delta[:, 0].clone()
    rows, i, j, r, l, small, scale = geometry(q, u)
    saved = s[rows, 0, i, l] + k[rows, 0, i] * u[rows, l]
    amount = b.vec((code + 1) / 256.0)
    actual = k.clone()
    shift = torch.where(small, 0.0, amount)
    actual[rows, 0, i] += shift
    actual[rows, 0, j] -= shift * r
    live = s + w.outer(actual, delta)
    fallback = torch.where(small, amount, 0.0)
    live[rows, 0, i, 0] += fallback
    live[rows, 0, j, 0] -= fallback * r
    read = (live[rows, 0, i, l] - saved) / scale
    got = (256 * read.numpy()).round().astype(int) - 1
    return live, (saved, u), got, actual


def undo(live, q, backup):
    saved, u = backup
    rows, i, j, r, l, small, scale = geometry(q, u)
    recover = (live[rows, 0, i, l] - saved) / scale
    delta = torch.where(small[:, None], u.new_tensor([1.0, 0.0]), u) * recover[:, None]
    live[rows, 0, i] -= delta
    live[rows, 0, j] += delta * r[:, None]


def circuit(args, code):
    s, _, reads = key.m.f.prefix(args)
    q, k, v, _, beta = args
    for j in range(3):
        a = k[:, 7, j]
        delta = beta[:, 7, j, :, None] * (v[:, 7, j] - w.project(s, a))
        if j < 2:
            s = s + w.outer(a, delta)
        else:
            s, backup, got, actual = write(s, q[:, 7], a, delta, code)
    last = torch.where((k != 0).any(dim=(1, 2, 4))[..., None], w.read(s, q[:, 7]), 0.0)
    return torch.stack([*reads, last], 1), s, backup, got, actual


def amend(system, rng, params, u, v, rate):
    base, head, _, net, rho, k, wires = system
    old, notes = layer.history(rng, wires, u, rate)
    dev, obs, event, x, cue, args, plain = layer.batch(system, rng, v, rate)
    first = g.evidence(net, k, event, obs)
    pair, e = params["pair"], params["eps"]
    frozen = [
        r.copy()
        for r in (
            old.i,
            old.j,
            old.y,
            old.z,
            event.i,
            event.j,
            event.y,
            event.z,
            obs,
            notes,
        )
    ]
    aux = fast.prepare(net)
    clean = key.unroll(key.m.f.prefix(args)[0], args, 7)
    future = layer.batch(system, rng, u, rate)[5]
    target = layer.old.follow(clean, future)
    errors = []

    def replay(data, fixed):
        s = g.reset(layer.start(net, k, old, data, params), 35)
        p = model.scan(s, first, pair, e)[0]
        tab = key.full(g.signed(p, rho, cue.numpy()) * (1 - e)) / 16
        code, ctx = fast.plan(
            fast.control.posterior(net, event, tab), dev.task, event, aux
        )
        y, live, backup, got, actual = circuit(args, code)
        assert np.array_equal(got, code)
        assert sum(t.untyped_storage().nbytes() for t in backup) == 24 * len(code)
        logits = g.fit.a.replay(base, x, y) @ head
        assert torch.equal(logits.sign(), (plain @ head).sign())
        errors.append(float(abs(logits - plain @ head).max()))
        inter = live.numpy().copy()
        choice = b.t.choose(event, fast.finish(got, ctx))
        assert np.array_equal(choice, b.t.choose(event, fast.finish(code, ctx)))
        j = event.j if fixed else choice
        rec = z.execute(dev, event, j)
        val = b.decode(net, rec, tab).round(12)
        state = model.scan(s, g.evidence(net, k, rec, obs), pair, e)[1]
        undo(live, args[0][:, 7], backup)
        errors.extend(
            [
                float((live - clean).abs().max()),
                float((target - layer.old.follow(live, future)).abs().max()),
            ]
        )
        return {
            "prior": s,
            "p": p,
            "state": state,
            "live": inter,
            "key": actual.numpy(),
            "code": got,
            "restored": live.numpy(),
            "logits": logits.numpy(),
            "j": j,
            "y": rec.y,
            "z": rec.z,
            "val": val,
            "decision": c.take(val, dev.task) >= 0,
        }

    edited = notes.copy()
    edited[:40, 0] *= -1
    changes = []
    for fixed in (True, False):
        before, after = replay(notes, fixed), replay(edited, fixed)
        for source, ref in ((notes, before), (edited, after)):
            actual = replay(source, fixed)
            assert all(np.array_equal(actual[k], v) for k, v in ref.items())

        def changed(a, b):
            return int(np.any(abs(a - b) > 1.0e-10, axis=(1, 2)).sum())

        changes.append(
            [
                changed(before["key"], args[1][:, 7, 2].numpy()),
                changed(before["key"], after["key"]),
                int((before["code"] != after["code"]).sum()),
                int((before["j"] != after["j"]).sum()),
                int((before["decision"] != after["decision"]).sum()),
            ]
        )
    assert all(
        np.array_equal(a, v)
        for a, v in zip(
            frozen,
            (
                old.i,
                old.j,
                old.y,
                old.z,
                event.i,
                event.j,
                event.y,
                event.z,
                obs,
                notes,
            ),
            strict=True,
        )
    )
    assert max(errors) < 1.0e-10
    return changes, max(errors)


def trial(seed, rate):
    rng = np.random.default_rng(seed)
    system = g.setup(seed, rng)
    params = model.train(system, rng, rate)
    rows = [amend(system, rng, params, u, v, rate) for u, v, _ in model.PATHS]
    return {"rows": [r[0] for r in rows], "error": max(r[1] for r in rows)}


def study(seeds=SEEDS):
    torch.set_num_threads(1)
    return [trial(s, r) for s, r in zip(seeds, model.RATES, strict=True)]


if __name__ == "__main__":
    print(json.dumps(study(), sort_keys=True, allow_nan=False))
