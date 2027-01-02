"""Condition a shared nonlinear feature gate on the actual second observation."""

import json

import numpy as np
import rtm_repair_memodaydory_silverbloomheron as b
import torch
from rtm_repair_memodaydory_dewstonejay import (
    DT,
    a,
    distribution,
    features,
    g,
    h,
    j,
    l,
    predict,
    rank,
    release,
    visible,
    z,
)
from rtm_repair_memodaydory_silverbloomheron import u

SEEDS = range(270701001, 270701009)


def posterior(gm, ev):
    mass = gm * ev
    assert mass.sum() > 0
    return mass / mass.sum()


def teach(seed):
    counts = h.train(seed)
    prior = np.zeros(16)
    for block in range(2):
        for k in range(8):
            state = l.start()
            signs = []
            for row, ev in l.sample(seed, block, k, counts, h.normal):
                signs.append(row[6])
                state, mass = l.advance(state, ev, signs)
                prior += np.log(mass)
    samples = []
    traces = []
    for block in (2, 3):
        for k in range(8):
            rows = []
            trace = []
            laws, _ = z.v.c.sharpen(counts[k % 2])
            for n, event in enumerate(h.release(seed, block, k)):
                board, scout, _, _, mask = event

                def cycle(tabs, bits, pool, n=n, block=block):
                    return (n + block) % 3

                raw = l.h.pull(z.law(counts[board.flag]), event, cycle)
                x, y = map(int, raw[7][2:4])
                ev = j.menu(laws, board, scout, x, mask)[:, raw[2], y].sum(-1)
                row = (*raw[:3], ev, *raw[4:7], (x, y))
                rows.append((row, visible(row, scout, mask)))
                # The original trained relation, before any online revision.
                q = z.v.c.sharpen(counts[board.flag])[1][10:]
                trace.append((row, np.asarray(q) @ ev))
            samples.append(rows)
            traces.append(trace)
    gate = h.c.learn(h.c.pack(traces), prior, True)
    params = counts, prior, [gate]
    dataset = []
    for k, rows in enumerate(samples):
        _, state, coef = j.prepare(params, k % 2)
        signs = []
        for row, known in rows:
            x, p = features(known, j.marginal(state))
            post = posterior(j.marginal(state), row[3])
            dataset.append((x, p, known, post, row[1], dict(enumerate(row[4]))))
            signs.append(row[6])
            state = j.update(state, row[3], signs, coef)
    data = []
    applied = []
    raw = []
    for x, p, known, post, s, answers in dataset:
        mapping = known[-1]
        assert not s.done and len(s.calls["same"]) == 2
        hit = s.grade(answers)
        (target,) = [i for i, u in enumerate(mapping) if all(hit[u])]
        data.append((x, p, target))
        applied.append((*features(known, post), target))
        raw.append((known, post, target))

    def tensors(data):
        X, P, Y = map(np.stack, zip(*data, strict=True))
        assert len(Y) == 384
        return (
            torch.tensor(X, dtype=DT),
            torch.tensor(P, dtype=DT),
            torch.tensor(Y, dtype=torch.long),
        )

    return params, tensors(data), tensors(applied), raw


def read(known, post, gm, base, order, weights, forward, external):
    w, v, prev = weights
    pred = u.read(known, post, base, order, (w, v), forward, external)
    pre_x, pre_p = features(known, gm)
    x, p = features(known, post)
    for name, obs, rel, coef in (
        ("before", pre_x, pre_p, prev),
        ("both_pre", pre_x, pre_p, w),
        ("mode_pre", pre_x, p, w),
        ("relation_pre", x, pre_p, w),
    ):
        pred[name] = distribution(predict(obs, rel, coef, True, forward), known[2])
    return pred


def revise(trace, state, coef, weights, broken, forward=b.shared):
    signs = []
    history = []
    for n, (row, known) in enumerate(trace):
        x, p = features(known, posterior(j.marginal(state), row[3]))
        probs = distribution(predict(x, p, weights[0], True, forward), known[2])
        signs.append(row[6] ^ int(broken and n in (3, 9, 15)))
        state = j.update(state, row[3], signs, coef)
        history.append((state, probs))
    return history


def restore(trace, start, coef, weights, reference, forward=b.shared):
    bad = revise(trace, start, coef, weights, True, forward)
    for flag in (False, True, False):
        replay = revise(trace, start, coef, weights, flag, forward)
        for (s, p), (prior_state, q) in zip(
            replay, bad if flag else reference, strict=True
        ):
            assert (
                s.tobytes() == prior_state.tobytes()
                and p.tobytes() == q.tobytes()
                and rank(p) == rank(q)
            )
    return bad


def collect(
    seed,
    k,
    pattern,
    params,
    weights,
    forward=b.shared,
    external=b.external,
    reader=read,
):
    laws, initial, coef = j.prepare(params, k % 2)
    state = other = initial
    base = j.marginal(initial)
    trace = []
    ref = []
    records = []
    signs = []
    rng = a.stream(seed, 99, k)
    for event in release(seed, k, pattern):
        board, scout, _, _, mask = event
        gm = j.marginal(state)
        row, _, q = j.transact(event, laws, gm, False)
        x, y = row[7]
        full = np.stack([g.menu(law, board, scout.cell, x, mask) for law in laws])
        explicit = j.votes(full, row[5], j.marginal(other), True)
        assert np.max(abs(q - explicit)) < 1e-11
        i = row[2]
        assert i == rank(explicit.max(2).sum(1))
        known = visible(row, scout, mask)
        post = posterior(gm, row[3])
        alt = j.marginal(
            other * full[:, i, y].sum(2)[:, None, None, None, None, None, :]
        )
        assert np.max(abs(post - alt / alt.sum())) < 1e-11
        preds = reader(
            known, post, gm, base, rng.permutation(4), weights, forward, external
        )
        assert not np.any(explicit[..., 4:])
        preds["analytic"] = explicit[i, y, :4] / explicit[i, y].sum()
        assert rank(preds["memory"]) == rank(preds["direct"])
        signs.append(row[6])
        state = j.update(state, row[3], signs, coef)
        other = j.update(other, full[:, i, y].sum(2), signs, coef, "direct")
        assert np.abs(state - other).sum() < 2e-11
        trace.append((row, known))
        ref.append((state, preds["memory"]))
        records.append((row, preds))
    damaged = restore(trace, initial, coef, weights, ref, forward)
    return records, damaged


def trial(seed, k, pattern, params, weights):
    return u.score(seed, k, pattern, *collect(seed, k, pattern, params, weights))


def batch(seed, idx):
    params, prev, applied, _ = teach(seed)
    init = b.narrow(u.start(seed))
    weights = [u.fit(applied, init, early, b.shared) for early in (True, False)]
    weights.append(u.fit(prev, init, True, b.shared))
    return [trial(seed, k, u.KINDS[(idx + k) % 4], params, weights) for k in range(8)]


def study(seeds):
    return {
        "version": a.version(),
        "torch": str(torch.__version__),
        "batches": [batch(s, idx) for idx, s in enumerate(seeds)],
    }


if __name__ == "__main__":
    print(json.dumps(study(SEEDS), sort_keys=True, allow_nan=False))
