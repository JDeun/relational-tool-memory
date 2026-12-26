"""R1996. Matched prefix features of the two extreme single-withdrawal candidates."""

import numpy as np
import rtm_carry_delivery_stopping_data as data
import rtm_carry_delivery_withdrawal as old
import torch

run = data.run
sha = data.sha
PATH = old.PATH.with_name("rtm-autoresearch-1996-withdrawal-data.npz")
LOCK = "e2b0e9233b47d2225a000945d76896b912c87af3309d1c169515381195ce8cd0"
WEIGHT = np.array([0.5] + [1 / 16] * 8)


def sample(n, seed):
    rng = np.random.default_rng(seed)
    return np.column_stack(
        [
            np.zeros(n, int),
            *(rng.choice(256, (n, 4), p=q) for q in run.priors()[[3, 4]]),
        ]
    )


def extremes(pred):
    sel = np.stack([pred.argmin(0), pred.argmax(0)], -1)
    vals = np.take_along_axis(pred.transpose(1, 2, 0), sel, axis=-1)
    assert (vals[..., 0] <= pred[0]).all() and (vals[..., 1] >= pred[0]).all()
    return sel, vals


def rows(base, values, den, choices, i, flips, pred):
    ts = base["steps"][i]
    off = base["offsets"][i]
    received = flips ^ base["original"][i]
    rank, slot = choices[i, :, 0]
    loc = slot[received]
    when = ts[rank[received]]
    known = run.MASKS[flips, loc]
    sel, vals = extremes(pred)
    x = np.zeros((*sel.shape, 2, 8))
    idx = run.indices(ts, off, 0)
    for j, t in enumerate(ts):
        u, v, k = np.where(sel == j + 1)
        if not len(u):
            continue
        assert (v >= t).all() and (v >= when[u]).all() and (loc[u] != j).all()
        m = 2 ** (j + 1)
        past = data.data.snapshot(values[:, idx[:m, t]], j)
        word = received[u]
        x[u, v, k, 0] = np.column_stack(
            [
                run.MASKS[word, j],
                past[word % m],
                np.full(len(u), (j + 1) / 8),
                (v - t) / 64,
            ]
        )
        a = den[loc[u], known[u], idx[word, v]]
        b = den[loc[u], known[u], idx[word ^ (1 << j), v]]
        delta = vals[u, v, k] - pred[0, u, v]
        x[u, v, k, 1] = np.column_stack(
            [
                pred[0, u, v],
                delta,
                np.sign(delta),
                a / (a + b),
                known[u],
                (j - loc[u].astype(int)) / 8,
                (v - when[u]) / 64,
                np.ones(len(u)),
            ]
        )
    assert np.isfinite(x).all()
    return x, sel.astype(np.uint8), np.concatenate([pred[0, ..., None], vals], -1)


def build(base, values, p, den, choices, seed):
    paths = sample(len(choices), seed)
    parts = []
    for i, flips in enumerate(paths):
        pred = old.forecasts(base, p, den, choices, i)[:, flips]
        parts.append(rows(base, values, den, choices, i, flips, pred))
    x, sel, prob = map(np.stack, zip(*parts, strict=True))
    np.testing.assert_array_equal(x[..., 1, 1], prob[..., 1:] - prob[..., :1])
    assert np.array_equal(sel != 0, x[..., 1, 1] != 0)
    return {"x": x, "sel": sel, "prob": prob, "paths": paths}


def training():
    values, base, y = data.training()
    p, impact = data.study.conditional(values, base["steps"], base["predictions"][-1])
    choices = []
    for i, ts in enumerate(base["steps"]):
        pos = run.indices(ts, base["offsets"][i], 0)[:, ts]
        choices.append(np.stack(data.study.choose(impact[:, pos].transpose(2, 1, 0))))
    # R1930's forecast also returns the unused interval comparison. Only joint
    # and its pre-check mixture are used. Keep the original eight priors.
    base["predictions"] = run.integrate(values, base["steps"], run.priors())
    den = old.evidence(values, base["steps"], p)
    train = build(base, values, p, den, np.stack(choices), 199601)
    train["y"] = y
    return train


def held():
    assert sha(old.PATH) == LOCK
    record, base, p, den, choices = old.prepare()
    old.verify(record)
    with np.load(data.tree.PATH, allow_pickle=False) as f:
        values = f["tree"]
    return build(base, values, p, den, choices, 199602)


def prepare():
    doc = training()
    test = held()
    doc.update({"test_" + k: v for k, v in test.items()})
    doc.update(source=np.array(LOCK), train=np.array(data.data.TRAIN), weight=WEIGHT)
    return doc


if __name__ == "__main__":
    torch.set_num_threads(1)
    doc = prepare()
    data.save(PATH, doc)
    for k in ("x", "test_x"):
        print(k, doc[k].shape, np.count_nonzero(doc[k][..., 1, 1]))
