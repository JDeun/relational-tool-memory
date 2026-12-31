"""Preserve both mode marginals without retaining the joint latent tensor."""

import json

import numpy as np
import rtm_repair_memodaydory_juneharborpipit as b
from rtm_repair_memodaydory_juneharborpipit import a, c, d, e, f, h, j, rank, u, v

SEEDS = range(274501001, 274501009)


def start(params, flag):
    counts, prior, weights = params
    laws, chosen = j.z.v.c.sharpen(counts[flag])
    q = j.b.start(prior)
    matrix = np.outer(np.asarray(chosen[10:], float), j.b.mode(q))
    assert abs(matrix.sum() - 1) < 1e-11
    return laws, (matrix, q), weights[0]


def expand(pair):
    matrix, q = pair
    return (matrix / matrix.sum(0))[:, None, None, None, None, None, :] * q


def project(full):
    return j.marginal(full), full.sum(0)


def advance(pair, ev, signs, coef):
    matrix, q = pair
    mass = matrix * ev
    post = mass / mass.sum()
    strength = mass.sum(0) / matrix.sum(0)
    after = q * (post.sum(0) / matrix.sum(0))
    x = np.array(
        [
            1.0,
            2 * q[0].sum() - 1,
            2 * after[0].sum() - 1,
            abs(strength[0] - strength[1]) / strength.sum(),
        ]
    )
    change = 1 / (1 + np.exp(-coef @ x))
    nxt = np.zeros_like(q)
    transition = np.empty((2, 2))
    for mode in (0, 1):
        channel = j.b.advance(q, np.eye(2)[mode], signs, change=change)
        transition[mode] = j.b.mode(channel)
        nxt += post[:, mode].sum() * channel
    out = j.MOVE.T @ (post @ transition)
    assert np.max(abs(out.sum(0) - j.b.mode(nxt))) < 1e-11
    return out, nxt


def replay(trace, state, coef, model, broken, step=advance):
    logs, signs = [], []
    for n, (info, bit) in enumerate(trace):
        p = h.predict(e.posterior(state[0], info[0]), info, model)
        signs.append(bit ^ int(broken and n in (3, 9, 15)))
        state = step(state, info[0], signs, coef)
        logs.append((state, p["memory"]))
    return logs


def verify(trace, initial, coef, model, ref, step=advance):
    bad = replay(trace, initial, coef, model, True, step)
    for flag in (False, True, False):
        check = replay(trace, initial, coef, model, flag, step)
        for (state, p), (st, pt) in zip(check, bad if flag else ref, strict=True):
            assert all(
                x.tobytes() == y.tobytes() for x, y in zip(state, st, strict=True)
            )
            assert p.tobytes() == pt.tobytes() and rank(p) == rank(pt)
    return bad


def live(seed, k, kind, interrupt, params, weights, model):
    laws, initial, coef = start(params, k % 2)
    state = initial
    # Validation allocates a full tensor for the independent reference only.
    full = j.prepare(params, k % 2)[1]
    assert abs(full - expand(state)).sum() < 1e-11
    logs, ref, signs, trace = [], [], [], []
    for event in d.release(seed, k, kind, interrupt):
        gm = state[0]
        row, tabs, q = j.transact(event, laws, gm, False)
        other = j.marginal(full)
        explicit = j.votes(tabs, row[5], other, True)
        assert (
            row[2] == rank(explicit.max(2).sum(1)) and np.max(abs(q - explicit)) < 1e-11
        )
        info = d.inputs(row, tabs, u.visible(row, event[1], event[4]), weights)
        p = h.predict(e.posterior(gm, row[3]), info, model)
        direct = h.predict(e.posterior(other, row[3]), info, model)["direct"]
        assert abs(p["memory"] - direct).max() < 1e-11 and rank(p["memory"]) == rank(
            direct
        )
        preds = {
            "memory": p["memory"],
            "direct": direct,
            "table_here": p["analytic"],
            "neural": p["neural"],
            "erased": p["erased"],
            "opposite": p["opposite"],
            "local_residual": p["residual"],
        }
        signs.append(row[6])
        state = advance(state, row[3], signs, coef)
        projected = project(j.update(full, row[3], signs, coef, "direct"))
        assert all(
            abs(x - y).sum() < 1e-10 for x, y in zip(state, projected, strict=True)
        )
        full = expand(projected)
        logs.append((row, preds))
        trace.append((info, row[6]))
        ref.append((state, p["memory"]))
    return logs, verify(trace, initial, coef, model, ref), ref


def trial(seed, k, kind, interrupt, params, weights, model):
    args = seed, k, kind, interrupt, params, weights, model
    active, bad, ref = live(*args)
    table, _, _ = v.live(*args, False)
    summary = c.score(seed, k, kind, [active, table], bad)
    summary["interrupt"] = interrupt
    summary["damaged_answers"] = sum(
        rank(p) != rank(q) for (_, p), (_, q) in zip(ref, bad, strict=True)
    )
    summary["clock_diff"] = sum(
        row[7] != r[7] for (row, _), (r, _) in zip(active, table, strict=True)
    )
    return summary


def batch(seed, idx, weights, model):
    params = j.h.fit(seed)
    return [
        trial(
            seed, k, u.KINDS[(idx + k) % 4], (idx + k) % 8 >= 4, params, weights, model
        )
        for k in range(8)
    ]


def study(seeds):
    weights, _ = f.develop(seeds[0] + 30000, 4)
    before = f.snapshot(weights)
    model = b.reader(seeds[0] + 40000, weights)
    reports = [batch(s, i, weights, model) for i, s in enumerate(seeds)]
    assert before == f.snapshot(weights)
    q = j.b.start(np.zeros(16))
    return {
        "version": a.version(),
        "batches": reports,
        "fit": [10 * q.size, q.size + 20],
    }


if __name__ == "__main__":
    print(json.dumps(study(SEEDS), sort_keys=True, allow_nan=False))
