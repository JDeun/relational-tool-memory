"""R2008. Distinguish a rare report from a likely delivery error after one check."""

import numpy as np
import rtm_carry_delivery_replay_policy as train
import torch

data = train.data
run = data.run
sha = data.sha
PATH = train.source.PATH.with_name("rtm-autoresearch-2008-endpoint-posterior.npz")
NAMES = ("initial", "rarity", "posterior")


def posterior(values, starts, count, words, located, verified, candidate):
    # Prefix indices are relative to the first branch at the current request.
    assert np.all(located != candidate)
    assert np.all(2 ** np.maximum(located, candidate) < count)
    result = np.zeros((len(count), 5))
    prior = run.priors()[-1]
    for k in np.unique(count):
        ids = np.where(count == k)[0]
        errors = np.arange(k)
        weights = prior.reshape(-1, k).sum(0)
        for offset in range(0, len(ids), 2048):
            s = ids[offset : offset + 2048]
            obs = words[s, None] % k
            # Integrate over the unknown original prefix for every possible error.
            idx = starts[s, None] + (obs ^ errors)
            log, forecast = values[:, idx]
            mass = np.exp(log - log.max(1, keepdims=True))
            match = run.MASKS[:k, located[s]].T == verified[s, None]
            unnorm = weights * match * mass
            den = unnorm.sum(1)
            other = (obs ^ errors) ^ (1 << candidate[s, None])
            alt = (
                weights
                * match
                * np.exp(values[0, starts[s, None] + other] - log.max(1, keepdims=True))
            ).sum(1)
            probability = den / (den + alt)
            flip = run.MASKS[:k, candidate[s]].T
            on = unnorm * flip
            off = unnorm * (1 - flip)
            assert min(on.sum(1).min(), off.sum(1).min()) > 0
            z = on.sum(1) / den
            a = (off * forecast).sum(1) / off.sum(1)
            b = (on * forecast).sum(1) / on.sum(1)
            base = (unnorm * forecast).sum(1) / den
            np.testing.assert_allclose((1 - z) * a + z * b, base, rtol=0, atol=1e-13)
            result[s] = np.column_stack([z, a, b, base, probability])
    return result


def choose(scores, valid):
    score = np.where(valid, scores, -1.0)
    best = score.max(-1)
    return np.where(best > 0.5, 1 + score.argmax(-1), 0).astype(np.uint8)


def prepare():
    assert sha(train.source.PATH) == train.LOCK
    assert sha(data.old.PATH) == data.LOCK and sha(data.data.tree.PATH) == run.LOCK
    assert (
        sha(run.PATH)
        == "8951d4b60c36c5e4ef4f82603c9c31fcc28db1bf92cb0b8c9e27e5e9477f3302"
    )
    with np.load(train.source.PATH, allow_pickle=False) as f:
        x = f["test_x"]
        slots = f["test_sel"].astype(int)
        paths = f["test_paths"]
        np.testing.assert_array_equal(paths, data.sample(384, 199602))
    with np.load(data.data.tree.PATH, allow_pickle=False) as f:
        values = f["tree"]
    with np.load(data.old.PATH, allow_pickle=False) as f:
        decisions = f["decisions"]
    with np.load(run.PATH, allow_pickle=False) as f:
        steps, original, offsets = (f[k] for k in ("steps", "original", "offsets"))
    valid = slots != 0
    i, u, t, _j = np.where(valid)
    candidate = slots[valid] - 1
    words = original[i] ^ paths[i, u]
    rank = decisions[i, 0, words].astype(int)
    loc = decisions[i, 1, words].astype(int)
    assert (loc <= rank).all() and (steps[i, rank] <= t).all()
    verified = x[valid][:, 1, 4].astype(int)
    np.testing.assert_array_equal(verified, run.MASKS[paths[i, u], loc])
    counts = 2 ** (steps[:, :, None] <= np.arange(64)).sum(1)
    starts = offsets[: len(steps), None] + counts.cumsum(1) - counts
    out = posterior(values, starts[i, t], counts[i, t], words, loc, verified, candidate)
    np.testing.assert_allclose(out[:, 3], x[valid][:, 1, 0], rtol=0, atol=2e-12)
    np.testing.assert_allclose(out[:, 4], x[valid][:, 1, 3], rtol=0, atol=2e-12)
    scores = np.zeros((3, *slots.shape))
    scores[:, valid] = np.stack([x[valid][:, 0, 1], 1 - out[:, 4], out[:, 0]])
    assert np.isfinite(scores).all() and 0 <= scores.min() <= scores.max() <= 1
    return {
        "source": np.array(train.LOCK),
        "names": np.array(NAMES),
        "scores": scores,
        "conditional": out[:, 1:3],
        "choices": choose(scores, valid),
    }


if __name__ == "__main__":
    torch.set_num_threads(1)
    train.data.data.save(PATH, prepare())
