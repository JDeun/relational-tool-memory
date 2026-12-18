"""R1904. Compare error processes on the same 256 interpretations of eight checks."""

import json
from time import perf_counter

import numpy as np
import rtm_carry_delivery_tree as tree
import torch

LOCK = "e312807c34579902666e030cc320a1e3f284a9d3f44d1e4a241ca47d9a414cdf"
PATH = tree.PATH.with_name("rtm-autoresearch-1904-delivery.npz")
TIMES = PATH.with_name("rtm-autoresearch-1904-times.json")
NAMES = (
    "accept",
    "ignore",
    "iid10",
    "iid20",
    "persistent",
    "interval",
    "half",
    "mixture",
)
IDS = np.arange(256)
MASKS = (IDS[:, None] >> np.arange(8)) & 1


def priors():
    def independent(rate):
        return np.prod(np.where(MASKS, rate, 1 - rate), axis=1)

    def interval(rate):
        z = np.zeros(256)
        z[tree.prior.INTERVALS @ (2 ** np.arange(8))] = (1 - rate) / 36
        z[0] = rate
        return z

    prob = np.where(MASKS[:, 0], 0.2, 0.8)
    for j in range(1, 8):
        rate = np.where(MASKS[:, j - 1], 0.75, 0.0625)
        prob *= np.where(MASKS[:, j], rate, 1 - rate)
    mix = 0.5 * independent(0) + 0.25 * (independent(0.2) + prob)
    q = np.stack(
        (
            independent(0),
            independent(0.5),
            independent(0.1),
            independent(0.2),
            prob,
            interval(0.8),
            interval(0.5),
            mix,
        )
    )
    np.testing.assert_allclose(q.sum(1), 1, atol=1e-14, rtol=0)
    np.testing.assert_allclose(q[-1] @ MASKS, 0.1, atol=1e-14, rtol=0)
    return q


def kernel(q, k):
    # Sum over future outcomes before comparing possible prefixes.
    prior = q.reshape(len(q), -1, k).sum(1)
    v = np.arange(k)
    return prior[:, v[:, None] ^ v]


def integrate(values, steps, q):
    counts = 2 ** (steps[:, :, None] <= np.arange(64)).sum(1)
    counts = counts.ravel()
    assert values.shape == (2, counts.sum()) and np.isfinite(values).all()
    starts = counts.cumsum() - counts
    out = np.full((len(q), values.shape[1]), np.nan)
    for k in np.unique(counts):
        idx = starts[counts == k][None, :] + np.arange(k)[:, None]
        log, prob = values[:, idx]
        mass = np.exp(log - log.max(axis=0))
        h = kernel(q, k).reshape(-1, k)
        den = h @ mass
        num = h @ (mass * prob)
        assert den.min() > 0
        out[:, idx] = (num / den).reshape(len(q), *idx.shape)
    assert out.min() >= -1e-12 and out.max() <= 1 + 1e-12
    return np.clip(out, 0, 1)


def indices(steps, offset, original):
    counts = 2 ** np.searchsorted(steps, np.arange(64), side="right")
    return offset + counts.cumsum() - counts + (IDS[:, None] ^ original) % counts


def verify(doc):
    assert str(doc["source"]) == LOCK and tuple(doc["names"]) == NAMES
    np.testing.assert_array_equal(doc["priors"], priors())
    a = doc["predictions"]
    steps = doc["steps"]
    ids = tree.prior.FLIPS @ (2 ** np.arange(8))
    old = tree.prior
    assert tree.sha(old.PATH) == tree.LOCK
    with np.load(old.PATH, allow_pickle=False) as f:
        np.testing.assert_array_equal(steps, f["steps"])
        ref = f["predictions"][:, [0, 2, 4, 5]].swapaxes(0, 1)
    for j, seq in enumerate(steps):
        index = indices(seq, doc["offsets"][j], doc["original"][j])
        np.testing.assert_allclose(
            a[:, index[ids]][[0, 1, 5, 6]], ref[:, :, j], rtol=0, atol=2e-11
        )
        assert np.ptp(a[1, index], axis=0).max() < 1e-12


def prepare():
    assert tree.sha(tree.PATH) == LOCK
    with np.load(tree.PATH, allow_pickle=False) as f:
        doc = {k: f[k] for k in ("original", "offsets", "steps")}
        assert str(f["source"]) == tree.LOCK
        values = f["tree"]
    q = priors()
    start = perf_counter()
    a = integrate(values, doc["steps"], q)
    elapsed = perf_counter() - start
    np.testing.assert_allclose(a[0], values[1], rtol=0, atol=1e-12)
    doc.update(
        {
            "predictions": a,
            "names": np.array(NAMES),
            "priors": q,
            "source": np.array(LOCK),
        }
    )
    verify(doc)
    return doc, elapsed


if __name__ == "__main__":
    torch.set_num_threads(1)
    doc, elapsed = prepare()
    if not PATH.exists():
        with PATH.open("xb") as f:
            np.savez_compressed(f, **doc)
        with TIMES.open("x") as f:
            json.dump({"integration": elapsed}, f)
    with np.load(PATH, allow_pickle=False) as f:
        for k, v in doc.items():
            np.testing.assert_array_equal(v, f[k])
    print(tree.sha(PATH), doc["predictions"].shape, elapsed)
