"""Rollback only the two touched rows. Do not keep a query alive to undo."""

import json

import numpy as np
import rtm_repair_memodaydory_duskyrail as keys
import rtm_repair_memodaydory_mistypipit as last
import torch

law, fast = last.law, keys.fast
g, b, z, key, layer = fast.g, fast.b, fast.z, fast.key, fast.layer
c, w = g.c, layer.w
SEEDS = range(116501001, 116501005)


def write(s, q, k, delta, code):
    assert len(code) <= 28
    live = s + w.outer(k, delta)
    actual = k.clone()
    got = np.full_like(code, 255)
    h = torch.from_numpy(np.flatnonzero(code != 255))
    if len(h) == 0:
        return live, (h.byte(), s.new_empty(0, 2, 2)), got, actual
    changed, _, read, act = keys.write(s[h], q[h], k[h], delta[h], code[h.numpy()])
    _, i, j, *_ = keys.geometry(q[h], delta[h, 0])
    backup = (
        (9 * h + 3 * i + j).byte(),
        torch.stack([live[h, 0, i], live[h, 0, j]], 1),
    )
    live[h] = changed
    actual[h] = act
    got[h.numpy()] = read
    return live, backup, got, actual


def undo(live, backup):
    code, val = backup
    if len(code):
        h = code.long()
        live[h // 9, 0, h // 3 % 3] = val[:, 0]
        live[h // 9, 0, h % 3] = val[:, 1]


def circuit(base, x, maps, code, sparse=True):
    args, u = last.project(base, x, maps)
    q, k, v, decay, beta = args
    s = (
        last.advance(x.new_zeros((len(x), 4, 3, 2)), args, 0, 7)
        * decay[:, 7, :, None, None]
    )
    for j in range(3):
        a = k[:, 7, j]
        delta = beta[:, 7, j, :, None] * (v[:, 7, j] - w.project(s, a))
        if j < 2:
            s = s + w.outer(a, delta)
        else:
            s, bak, got, act = (write if sparse else keys.write)(s, q, a, delta, code)
    return last.out(base, x, u, s, q), s, bak, got, act, q


def train(system, rng, rate):
    return law.fit(
        law.trainset(system[3], system[5], system[6], rng, True, rate), False
    )


def forecast(state, like, params, name="adaptive"):
    p, h, state, _ = law.advance(state, like, params)
    return law.mix(p, law.trust(params, h, name)), p, state


def amend(system, rng, params, u, v, rate):
    base, head, _, net, rho, k, wires = system
    old, notes = layer.history(rng, wires, u, rate)
    dev, obs, event, x, cue, args, plain = layer.batch(system, rng, v, rate)
    first = g.evidence(net, k, event, obs)
    e = params["eps"]
    maps = last.compile_maps(base, head)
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
        p = forecast((s, 0.5), first, params)[0]
        tab = key.full(g.signed(p, rho, cue.numpy()) * (1 - e)) / 16
        code, ctx = fast.plan(
            fast.control.posterior(net, event, tab), dev.task, event, aux
        )
        y, live, backup, got, actual, _ = circuit(base, x, maps, code)
        assert np.array_equal(got, code)
        assert sum(t.untyped_storage().nbytes() for t in backup) == 33 * int(
            (code != 255).sum()
        )
        logits = y @ head
        assert torch.equal(logits.sign(), (plain[:, -1] @ head).sign())
        errors.append(float(abs(logits - plain[:, -1] @ head).max()))
        inter = live.numpy().copy()
        choice = b.t.choose(event, fast.finish(got, ctx))
        assert np.array_equal(choice, b.t.choose(event, fast.finish(code, ctx)))
        j = event.j if fixed else choice
        rec = z.execute(dev, event, j)
        val = b.decode(net, rec, tab).round(12)
        _, _, (state, h) = forecast((s, 0.5), g.evidence(net, k, rec, obs), params)
        undo(live, backup)
        assert torch.equal(live, last.terminal(base, x, maps)[1])
        errors.extend(
            [
                float((live - clean).abs().max()),
                float((target - layer.old.follow(live, future)).abs().max()),
            ]
        )
        return {
            "h": h,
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
                int((before["code"] != 255).sum()),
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
    params = train(system, rng, rate)
    rows = [amend(system, rng, params, u, v, rate) for u, v, _ in law.paths(True)]
    return {"rows": [r[0] for r in rows], "error": max(r[1] for r in rows)}


def study(seeds=SEEDS):
    torch.set_num_threads(1)
    return [trial(s, r) for s, r in zip(seeds, law.RATES, strict=True)]


if __name__ == "__main__":
    print(json.dumps(study(), sort_keys=True, allow_nan=False))
