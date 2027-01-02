"""Use latent reliability to choose the next transition instead of mixing answers."""

import json

import numpy as np
import rtm_repair_memodaydory_meadowbriarauk as m
from rtm_repair_memodaydory_meadowbriarauk import a, l

SEEDS = range(266301001, 266301005)
GRID = np.concatenate([l.RATES, np.full_like(l.RATES, 0.5)])


def start(prior, wide=False):
    base = l.start(wide)
    weights = l.soft(prior).reshape((-1,) + (1,) * (base.ndim - 1))
    return np.stack([base * weights] * 2) * 0.5


def mode(st):
    return st.reshape(-1, 2).sum(0)


def compress(st, n):
    return np.stack([np.stack([l.u.compress(s, n) for s in row]) for row in st])


def advance(st, ev, signs, wide=False, forget=False, change=(0.1, 0.1)):
    post = st * ev
    post /= post.sum()
    x, y = change
    if wide:
        moved = np.einsum("ab,a...->b...", np.array([[1 - x, x], [y, 1 - y]]), post)
    else:
        moved = np.stack(
            [(1 - x) * post[0] + y * post[1], x * post[0] + (1 - y) * post[1]]
        )
    flat = moved.reshape((-1,) + st.shape[2:])
    mass = flat.reshape(len(GRID), -1).sum(1)
    # A zero-mass component contributes nothing after normalization.
    if not mass.all():
        flat[~mass.astype(bool)] = 1 / flat[0].size
    result, _ = l.advance(flat, np.ones(2), signs, wide, GRID)
    ret = (result * mass.reshape((-1,) + (1,) * (flat.ndim - 1))).reshape(st.shape)
    if forget:
        v = ret.reshape(2, -1).sum(1)
        ret = v.reshape((2,) + (1,) * (ret.ndim - 1)) * ret.sum(0)
    assert abs(ret.sum() - 1) < 1e-11
    return ret


def run(trace, prior, wide=False, forget=False, broken=False, rule=None):
    state = start(prior, wide)
    signs = []
    records = []
    for n, (row, ev) in enumerate(trace):
        records.append(compress(state, n) if wide else state)
        signs.append(row[6] ^ int(broken and n in (3, 9, 15)))
        change = (0.1, 0.1) if rule is None else rule(state, ev, signs)
        state = advance(state, ev, signs, wide, forget, change)
    return records


def replay(trace, prior, rule=None):
    clean = run(trace, prior, rule=rule)
    bad = run(trace, prior, broken=True, rule=rule)
    for flag in (False, True, False):
        again = run(trace, prior, broken=flag, rule=rule)
        for left, right in zip(bad if flag else clean, again, strict=True):
            assert left.tobytes() == right.tobytes()
    return clean, bad


def predict(trace, prior):
    clean, bad = replay(trace, prior)
    ext = run(trace, prior, wide=True)
    cut = run(trace, prior, forget=True)

    def extra(n, pred, diag):
        assert np.max(abs(clean[n] - ext[n])) < 1e-11
        diag.update(valid=round(1e9 * clean[n][0].sum()))
        pred.update(memory=mode(clean[n]), product=mode(cut[n]))
        return pred, diag, mode(ext[n]), mode(bad[n])

    return m.pending(trace, prior, extra)


def batch(seed):
    counts, prior = l.train(seed)
    return [
        m.score(seed, k, [predict(l.sample(seed, 4, k, counts, m.release), prior)])
        for k in range(8)
    ]


def study(seeds):
    return {"version": a.version(), "batches": [batch(seed) for seed in seeds]}


if __name__ == "__main__":
    print(json.dumps(study(SEEDS), sort_keys=True, allow_nan=False))
