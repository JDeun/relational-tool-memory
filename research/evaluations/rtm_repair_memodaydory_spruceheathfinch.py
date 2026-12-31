"""Store only a mass for the inactive channel and certify the mixed mode."""

import json

import numpy as np
from rtm_repair_memodaydory_snowyplainthrush import a, b, d, e, f, h, j, rank, u

SEEDS = range(274701001, 274701009)


def start(params, flag):
    counts, prior, weights = params
    laws, chosen = j.z.v.c.sharpen(counts[flag])
    mass = np.asarray(chosen[10:], float)
    block = j.b.start(prior)
    assert np.array_equal(block[1, ..., 0], block[1, ..., 1])
    on = mass[:, None, None, None, None, None] * block[0]
    off = mass[:, None, None, None, None] * block[1].sum(-1)
    return laws, (on, off), weights[0]


def expand(pair):
    on, off = pair
    return np.stack([on, np.repeat(off[..., None] * 0.5, 2, axis=-1)], axis=1)


def marginal(pair):
    on, off = pair
    return on.reshape(10, -1, 2).sum(1) + off.reshape(10, -1).sum(1)[:, None] * 0.5


def flow(block, n):
    first, once, again = [block[:, :, i] for i in range(3)]
    change = j.l.u.hazard(n) * first
    half = np.flip(change, axis=3) * 0.5
    return np.stack(
        [
            first - change,
            once + half,
            0.6 * again + 0.4 * np.flip(again, axis=3) + half,
        ],
        axis=2,
    )


def advance(pair, ev, signs, coef):
    on, off = pair
    gm = marginal(pair)
    z = (gm * ev).sum()
    evidence = ev[:, None, None, None, None, :] / z
    reliable = on * evidence
    strength = (gm * ev).sum(0) / gm.sum(0)
    x = np.array(
        [
            1.0,
            2 * on.sum() - 1,
            2 * reliable.sum() - 1,
            abs(strength[0] - strength[1]) / strength.sum(),
        ]
    )
    loss, gain = 1 / (1 + np.exp(-coef @ x))
    n = len(signs)
    active = flow((1 - loss) * reliable + gain * 0.5 * off[..., None] * evidence, n)
    passive = flow(loss * reliable.sum(-1) + (1 - gain) * off * evidence.mean(-1), n)
    rates = j.l.RATES
    flip = np.stack(
        [
            rates[:, [signs[-1 - k], 1 - signs[-1 - k]]]
            if n > k
            else np.repeat(rates.mean(1, keepdims=True), 2, axis=1)
            for k in range(3)
        ],
        axis=1,
    )
    p = flip[None, :, None, :, :, None]
    active = active * (1 - p) + active[..., ::-1] * p

    def move(x):
        return 0.96 * x + 0.04 * x.mean(0)

    result = move(active), move(passive)
    assert abs(sum(x.sum() for x in result) - 1) < 1e-11
    return result


def certify(post, obs, table, coef):
    x = np.array(
        [
            1.0,
            0.5 * abs(post - j.factor(post)).sum(),
            1 - post.sum(1).max(),
            post.sum(0).min(),
            obs[4],
            (1 + obs[1]) / 2,
        ]
    )
    weight = (x / x.sum()) @ coef
    gap = np.diff(np.sort(table)[-2:])[0]
    if (1 - weight) * gap > weight + 1.0e-9:
        return rank(table)
    return None


def replay(trace, state, coef, model, broken):
    signs, records = [], []
    for n, (info, bit) in enumerate(trace):
        p = h.predict(e.posterior(marginal(state), info[0]), info, model)
        signs.append(bit ^ int(broken and n in (3, 9, 15)))
        state = advance(state, info[0], signs, coef)
        records.append((state, p["memory"]))
    return records


def trial(seed, k, kind, interrupt, params, weights, model):
    laws, initial, coef = start(params, k % 2)
    state = initial
    full = j.prepare(params, k % 2)[1]
    assert np.allclose(expand(initial), full, atol=1e-12, rtol=0)
    records, signs, trace, ref = [], [], [], []
    certified = 0
    for event in d.release(seed, k, kind, interrupt):
        gm = marginal(state)
        row, tabs, q = j.transact(event, laws, gm, False)
        i, y = row[2], row[7][1]
        known = u.visible(row, event[1], event[4])
        post = e.posterior(gm, row[3])
        table = q[i, y, :4] / q[i, y].sum()
        decision = certify(post, known[0], table, model[0])
        if decision is None:
            info = d.inputs(row, tabs, known, weights)
            p = h.predict(post, info, model)
            decision = rank(p["memory"])
        else:
            certified += 1
            # Validation and probability scoring only, after fixing the class.
            info = d.inputs(row, tabs, known, weights)
            p = h.predict(post, info, model)
        other = j.marginal(full)
        explicit = j.votes(tabs, row[5], other, True)
        assert i == rank(explicit.max(2).sum(1)) and np.max(abs(q - explicit)) < 1e-11
        separate = h.predict(e.posterior(other, row[3]), info, model)
        assert (
            decision
            == rank(p["memory"])
            == rank(separate["memory"])
            == rank(separate["direct"])
        )
        assert np.max(abs(p["memory"] - separate["direct"])) < 1e-11
        preds = {
            "memory": p["memory"],
            "direct": separate["direct"],
            "table_here": p["analytic"],
            "analytic": separate["analytic"],
            "fixed_reader": separate["memory"],
            "neural": p["neural"],
            "erased": p["erased"],
            "opposite": p["opposite"],
            "output_fixed": separate["residual"],
            "table_fit": separate["table_fit"],
            "binary": separate["binary"],
        }
        signs.append(row[6])
        state = advance(state, row[3], signs, coef)
        full = j.update(full, row[3], signs, coef, "direct")
        assert np.max(abs(full[:, 1, ..., 0] - full[:, 1, ..., 1])) < 1e-12
        assert abs(full - expand(state)).sum() < 1e-10
        trace.append((info, row[6]))
        ref.append((state, p["memory"]))
        records.append((row, preds))
    bad = replay(trace, initial, coef, model, True)
    for flag in (False, True, False):
        check = replay(trace, initial, coef, model, flag)
        for (st, p), (prior, q) in zip(check, bad if flag else ref, strict=True):
            assert all(
                x.tobytes() == y.tobytes() for x, y in zip(st, prior, strict=True)
            )
            assert p.tobytes() == q.tobytes() and rank(p) == rank(q)
    report = u.score(seed, k, kind, records, bad)
    report["interrupt"] = interrupt
    report["certified"] = certified
    report["damaged_answers"] = sum(
        rank(p) != rank(q) for (_, p), (_, q) in zip(ref, bad, strict=True)
    )
    return report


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
        "fit": [10 * q.size, 10 * (q[0].size + q[1, ..., 0].size)],
    }


if __name__ == "__main__":
    print(json.dumps(study(SEEDS), sort_keys=True, allow_nan=False))
