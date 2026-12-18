"""R1907. Choose one signed confirmation to inspect after the fourth delivery."""

import json
from time import perf_counter

import numpy as np
import rtm_carry_delivery_mixture_score as prev
import torch

run = prev.run
tree = run.tree
LOCK = "8951d4b60c36c5e4ef4f82603c9c31fcc28db1bf92cb0b8c9e27e5e9477f3302"
PATH = run.PATH.with_name("rtm-autoresearch-1907-review.npz")
TIMES = PATH.with_name("rtm-autoresearch-1907-times.json")
RULES = ("impact", "likely", "uncertain", "oldest", "second", "third", "latest")


def decide(z, p):
    assert p.shape == (4, 2, *z.shape[1:]) and z.shape[0] == 4
    var = z * (1 - z)
    impact = var * (p[:, 0] - p[:, 1]) ** 2

    def pick(score):
        return np.argmax(score >= score.max(0) - 1e-12, axis=0)

    return np.stack(
        [pick(impact), pick(z), pick(var)] + [np.full(z.shape[1:], j) for j in range(4)]
    ), impact


def condition(values, steps, main):
    q = run.priors()[-1]
    counts = 2 ** (steps[:, :, None] <= np.arange(64)).sum(1)
    counts = counts.ravel()
    starts = counts.cumsum() - counts
    assert values.shape == (2, len(main)) and counts.sum() == len(main)
    # Before the fourth reply use the unverified mixture for every action.
    result = np.broadcast_to(main, (4, 2, len(main))).copy()
    location = starts.reshape(steps.shape[0], -1)[
        np.arange(len(steps)), steps[:, 3], None
    ] + np.arange(16)
    confidence = np.zeros((4, len(main)))
    prior = q[None, None, :] * (
        run.MASKS[:, :4].T[:, None, :] == np.arange(2)[None, :, None]
    )
    for k in np.unique(counts[counts >= 16]):
        idx = starts[counts == k][None, :] + np.arange(k)[:, None]
        log, prob = values[:, idx]
        w = np.exp(log - log.max(axis=0))
        h = run.kernel(prior.reshape(8, -1), k).reshape(-1, k)
        den = (h @ w).reshape(4, 2, *idx.shape)
        num = (h @ (w * prob)).reshape(den.shape)
        assert den.min() > 0
        result[:, :, idx] = num / den
        z = den[:, 1] / den.sum(1)
        confidence[:, idx] = z
        restored = (1 - z) * result[:, 0, idx] + z * result[:, 1, idx]
        np.testing.assert_allclose(
            restored, np.broadcast_to(main[idx], z.shape), atol=2e-12, rtol=0
        )
    assert result.min() >= -1e-12 and result.max() <= 1 + 1e-12
    return result.clip(0, 1), confidence[:, location], location


def prepare():
    doc = prev.load(LOCK)
    with np.load(tree.PATH, allow_pickle=False) as f:
        values = f["tree"]
    start = perf_counter()
    p, z, idx = condition(values, doc["steps"], doc["predictions"][-1])
    decision, impact = decide(z, p[:, :, idx])
    assert decision.shape == (len(RULES), 384, 16)
    assert 0 < z.min() <= z.max() < 1
    return {
        "source": np.array(LOCK),
        "rules": np.array(RULES),
        "predictions": p,
        "choice": decision,
        "posterior": z,
        "impact": impact,
        "location": idx,
    }, perf_counter() - start


if __name__ == "__main__":
    torch.set_num_threads(1)
    doc, elapsed = prepare()
    if not PATH.exists():
        with PATH.open("xb") as f:
            np.savez_compressed(f, **doc)
        with TIMES.open("x") as f:
            json.dump({"condition": elapsed}, f)
    with np.load(PATH, allow_pickle=False) as f:
        for k, v in doc.items():
            np.testing.assert_array_equal(v, f[k])
    print(tree.sha(PATH), doc["predictions"].shape, elapsed)
