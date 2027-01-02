"""Omit sign contractions when the response cannot change any decision."""

import json

import numpy as np
import rtm_repair_memodaydory_dawnoriole as a
import torch

b, w, z = a.b, a.w, a.z
SEEDS = range(95301001, 95301005)


def contraction(post, task, net, event, sparse):
    t = b.t.target(net, task)
    n = len(post)
    rate = net.rate[b.e.FLIP].T[:2][None] * event.due[:, None, None]
    mu = net.probe[b.e.FLIP].T
    T = (post[:, None, :] @ t)[:, 0]
    weight = post[:, None, :] * rate
    A = weight @ t
    if sparse:
        H = (weight * abs(mu[:2])) @ abs(t)
        eligible = abs(A) >= H
        idx, op = np.where(~eligible.all(-1))
        maximum = np.broadcast_to(abs(A)[:, :, None, :], (n, 2, 4, 4)).copy()
        U = (weight[idx, op, None, :] * mu[op[:, None] + 2 * np.arange(4)]) @ t[idx]
        maximum[idx, op] = np.maximum(maximum[idx, op], abs(U))
        work = [
            n * 2 - len(idx),
            int(eligible.sum()),
            int(eligible.all((-2, -1)).sum()),
        ]
    else:
        U = (np.tile(weight, (1, 4, 1)) * mu) @ t
        maximum = np.maximum(
            abs(A)[:, :, None, :], abs(U.reshape(n, 4, 2, 4).transpose(0, 2, 1, 3))
        )
        work = None
    total = abs(T[:, None] - A).sum(-1)[:, :, None] + maximum.sum(-1)
    return 0.935 * (0.5 + total.transpose(0, 2, 1).reshape(n, 8) / 8), work


def assess(system, rng, u, m):
    net, v, obs, event, weights, r, _x, _y, cue, p = a.inputs(system, rng, u, m)
    tables = z.reference(weights, obs, cue, r, system[5])
    tables = {k: tables[k] for k in ("adapter", "raw", "sign")}
    final = w.tail(p, w.write(p, r))[0]
    normal = w.tail(p, p.normal)[0]
    val = z.evidence(final, normal, cue[..., None] * p.q[:, 3], z.unit_response(p))
    tables["recurrent"] = b.probs(val.numpy())
    stats = {}
    out = {}
    for k, tab in tables.items():
        post = b.d.norm(b.e.posterior(net, event)[1] * tab[:, b.d.U])
        enum = b.t.utility(post, v.task, net, b.t.possible(net, event))
        dense, _ = contraction(post, v.task, net, event, False)
        sparse, work = contraction(post, v.task, net, event, True)
        err = max(float(abs(y - enum).max()) for y in (dense, sparse))
        assert err < 1e-11
        actions = [b.t.choose(event, t) for t in (enum, dense, sparse)]
        assert all(np.array_equal(j, actions[0]) for j in actions)
        record = z.execute(v, event, actions[0])
        reads = [b.decode(net, record._replace(j=j), tab) for j in actions]
        assert all(np.array_equal(y, reads[0]) for y in reads)
        stats[k] = [err, *work]
        out[k] = reads[0]
    return {"scores": b.h.grade(v, out, "adapter"), "work": stats}


def study(seeds=SEEDS):
    torch.set_num_threads(1)
    return z.h.report(
        [z.trial(seed, assess) for seed in seeds], seeds, "recurrent", z.N
    )


if __name__ == "__main__":
    print(json.dumps(study(), sort_keys=True, allow_nan=False))
