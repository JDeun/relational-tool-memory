"""Replay a corrected history with packed external coefficients and one live gate."""

import json

import numpy as np
import rtm_repair_memodaydory_paleauk as gate
import torch

g, b, z, c, key = gate.g, gate.b, gate.z, gate.c, gate.key
SEEDS = range(113501001, 113501005)


def pack(net, event, a, e):
    q = b.e.posterior(net, event)[1]
    Z = (q * key.full(a)[:, g.d.U]).sum(1)
    t = (1 - e) * Z / (e + (1 - e) * Z)
    return t, (a, Z)


def recover(state, q, aux):
    a, Z = aux
    return gate.mix(gate.read(state, q), key.full(a) / Z[:, None])


def amend(system, rng, params, u, v, rate):
    base, head, _, net, rho, k, wires = system
    old, notes = gate.history(rng, wires, u, rate)
    dev, obs, event, x, cue, args, plain = gate.batch(system, rng, v, rate)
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
    errors = []

    def replay(data, fixed):
        s = g.reset(gate.start(net, k, old, data, params), 35)
        p = g.scan(s, first, pair, e)[0]
        a = g.signed(p, rho, cue.numpy())
        t, aux = pack(net, event, a, e)
        Z = aux[1]
        errors.append(float(abs(t / (Z * (1 - t) + t) - (1 - e)).max()))
        y, live, backup = gate.circuit(args, t)
        q = args[0][:, 7]
        logits = gate.g.fit.a.replay(base, x, y) @ head
        assert torch.equal(logits.sign(), (plain @ head).sign())
        errors.append(float(abs(logits - plain @ head).max()))
        ref = gate.mix(*gate.normalized(net, event, a, e))
        assert np.array_equal(recover(live, q, aux), ref)
        j = event.j if fixed else key.choose(net, event, dev, recover(live, q, aux))
        rec = z.execute(dev, event, j)
        val = b.decode(net, rec, recover(live, q, aux)).round(12)
        state = g.scan(s, g.evidence(net, k, rec, obs), pair, e)[1]
        gate_state = live.numpy().copy()
        gate.replace(live, q, backup)
        return {
            "prior": s,
            "p": p,
            "state": state,
            "live": gate_state,
            "trust": t,
            "coeff": a,
            "Z": Z,
            "backup": backup.numpy(),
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
        changes.append(
            [
                int((abs(before["trust"] - after["trust"]) > 1.0e-10).sum()),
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
    return (
        changes,
        max(errors),
        int((before["coeff"].nbytes + before["Z"].nbytes) / len(obs)),
    )


def trial(seed, rate):
    rng = np.random.default_rng(seed)
    system = g.setup(seed, rng)
    params = gate.calibrate(system, rng, rate)
    rows = [amend(system, rng, params, u, v, rate) for u, v in gate.data.PATHS]
    return {
        "rows": [r[0] for r in rows],
        "error": max(r[1] for r in rows),
        "bytes": max(r[2] for r in rows),
    }


def study(seeds=SEEDS):
    torch.set_num_threads(1)
    return [trial(s, r) for s, r in zip(seeds, gate.data.RATES, strict=True)]


if __name__ == "__main__":
    print(json.dumps(study(), sort_keys=True, allow_nan=False))
