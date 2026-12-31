"""Average the predicted probabilities only after extracting conditional features."""

import json

import numpy as np
import torch
from rtm_repair_memodaydory_glenwillowlark import (
    DT,
    a,
    b,
    features,
    g,
    j,
    posterior,
    rank,
    release,
    teach,
    u,
    visible,
)

SEEDS = range(270901001, 270901005)


def atoms(known, order=None):
    obs, idx, _ = known
    if order is not None:
        idx = idx[order]
    m = np.tile([1.0, -1.0], 10)
    x = np.column_stack(
        [np.tile(obs, (20, 1)), m, obs[3] * (m if obs[4] else np.ones_like(m))]
    )
    same = u.LINK[:, idx[u.LEFT], idx[u.RIGHT]]
    p = np.repeat(np.column_stack([np.ones(10), 2 * same - 1]), 2, axis=0)
    return x, p


def pack(raw):
    rows = np.stack([np.column_stack(atoms(known)) for known, _, _ in raw])
    unique, inv = np.unique(rows.reshape(-1, 14), axis=0, return_inverse=True)
    x, p = torch.tensor(unique, dtype=DT).split(7, 1)
    ids = torch.tensor(inv.reshape(len(raw), 20), dtype=torch.long)
    masses = torch.tensor(np.stack([gm.ravel() for _, gm, _ in raw]), dtype=DT)
    labels = torch.tensor([y for _, _, y in raw], dtype=torch.long)
    return x, p, ids, masses, labels


@torch.enable_grad()
def fit(payload, init, early):
    x, p, ids, mass, labels = payload
    weights = [w.clone().detach().requires_grad_() for w in init]
    opt = torch.optim.Adam(weights, lr=0.03, foreach=False)
    for _ in range(96):
        opt.zero_grad(set_to_none=True)
        probs = torch.softmax(b.shared(x, p, weights, early), dim=-1)
        pred = (mass[:, :, None] * probs[ids]).sum(1)
        loss = torch.nn.functional.nll_loss(pred.clamp_min(1e-14).log(), labels)
        loss.backward()
        opt.step()
    return tuple(w.detach() for w in weights)


def train(raw, applied, init):
    data = pack(raw)
    weights = [fit(data, init, flag) for flag in (True, False)]
    weights.append(u.fit(applied, init, True, b.shared))
    return weights


def components(known, weights, early, order=None, reverse=False, outside=False):
    x, p = atoms(known, order)
    if reverse:
        p[:, 1:] *= -1
    logits = (
        b.external(x, p, weights)
        if outside
        else u.predict(x, p, weights, early, b.shared)
    )
    p = np.exp(logits - logits.max(-1, keepdims=True))
    return p / p.sum(1, keepdims=True)


def mix(gm, values, mapping):
    out = np.zeros(4)
    out[mapping] = gm.ravel() @ values
    assert abs(out.sum() - 1) < 1e-10
    return out


def read(known, post, gm, base, order, weights, forward, external):
    w, v, prior = weights
    mapping = known[2]
    first = components(known, w, True)
    second = components(known, v, False)
    explicit = components(known, w, True, outside=True)
    direct = sum(post[i, m] * explicit[2 * i + m] for i in range(10) for m in range(2))
    independent = np.zeros(4)
    independent[mapping] = direct
    x, p = features(known, post)
    out = {
        "memory": mix(post, first, mapping),
        "direct": independent,
        "late": mix(post, second, mapping),
        "early_shuffle": mix(post, components(known, w, True, order), mapping),
        "late_shuffle": mix(post, components(known, v, False, order), mapping),
        "opposite": mix(post, components(known, w, True, reverse=True), mapping),
        "fixed": mix(np.outer(base.sum(1), post.sum(0)), first, mapping),
        "erased": mix(np.outer(np.full(10, 0.1), post.sum(0)), first, mapping),
        "product": mix(j.factor(post), first, mapping),
        "mean": u.distribution(u.predict(x, p, prior, True, b.shared), mapping),
    }
    assert np.max(abs(out["memory"] - independent)) < 1e-11
    return out


def revise(trace, state, coef, weights, broken, forward=b.shared):
    signs = []
    history = []
    for n, (row, known) in enumerate(trace):
        post = posterior(j.marginal(state), row[3])
        probs = mix(post, components(known, weights[0], True), known[2])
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
    params, _, applied, raw = teach(seed)
    init = b.narrow(u.start(seed))
    weights = train(raw, applied, init)
    return [trial(seed, k, u.KINDS[(idx + k) % 4], params, weights) for k in range(8)]


def study(seeds):
    return {
        "version": a.version(),
        "torch": str(torch.__version__),
        "batches": [batch(s, idx) for idx, s in enumerate(seeds)],
    }


if __name__ == "__main__":
    print(json.dumps(study(SEEDS), sort_keys=True, allow_nan=False))
