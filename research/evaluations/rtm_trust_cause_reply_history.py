"""R1713. Estimate channel reliability using only previously corrected checks."""

import math

import numpy as np
import rtm_trust_cause_reply_noise as noise
import rtm_trust_cause_reply_training as train
import torch

seal = train.seal
PATH = seal.root / "rtm-autoresearch-1713-history.npz"
TRAIN = "c67089b954411440e94d1a55ed5eadfe222c9423f54e2cf1386836dce9cea2af"
MODES = ("updated", "beta", "one", "fixed", "high", "trust", "omit")
REGIMES = (0.01, 0.25)


def completed(latest):
    t = np.arange(latest.shape[-1])
    check = latest == t
    np.testing.assert_array_equal(
        latest, np.maximum.accumulate(np.where(check, t, -1), axis=1)
    )
    return np.maximum(0, np.cumsum(check, axis=1) - 1)


def count_mass(n, r):
    assert 0 <= r <= 1 and n.min() >= 0 and n.max() <= 7
    table = np.array(
        [
            [
                math.comb(i, k) * r**k * (1 - r) ** (i - k) if k <= i else 0.0
                for i in range(8)
            ]
            for k in range(8)
        ]
    )
    return table[:, n]


def posterior(n):
    k = np.arange(8)[:, None]
    low, high = (count_mass(n, r) for r in REGIMES)
    total = low + high
    mean = np.divide(
        low * REGIMES[0] + high * REGIMES[1],
        total,
        out=np.zeros_like(total),
        where=total > 0,
    )
    return {
        "updated": mean,
        "beta": np.minimum(0.5, (k + 1) / (10 + n)),
        "one": 0.01,
        "fixed": 0.13,
        "high": 0.25,
        "trust": 0.0,
        "omit": 0.5,
    }


def recover(q, rate, seen):
    return np.divide(
        rate,
        rate + (1 - 2 * rate) * q,
        out=np.zeros(np.broadcast_shapes(q.shape, seen.shape, np.shape(rate))),
        where=seen,
    )


def event_mass(n, r):
    p = count_mass(n, r)
    return np.stack([(1 - r) * p, r * p])


def inputs(path, lock):
    assert seal.sha(path) == lock
    with np.load(path, allow_pickle=False) as f:
        latest = f["latest"]
        w = f["weight"].reshape(2, -1)
        z = f["joint"].reshape(3, -1, 4, 2)
    assert ((latest == np.arange(64)).sum(-1) == 8).all()
    seen = latest.ravel() >= 0
    np.testing.assert_allclose(w.sum(0), seen.astype(float), atol=1e-10, rtol=0)
    return completed(latest).ravel(), seen, w, z


def build(path, lock):
    n, seen, q, z = inputs(path, lock)
    available = (np.arange(8)[:, None] <= n) & seen
    p = z[..., 1].sum(-1)
    forecasts = {}
    for key, rate in posterior(n).items():
        w = recover(q[:, None, :], rate, available)
        forecasts[key] = p[:2, None] + w * (p[2] - p[:2, None])
    # Independent calculation sums the joint contributions before normalization.
    num = np.zeros_like(forecasts["updated"])
    den = np.zeros_like(num)
    for r in REGIMES:
        mass = count_mass(n, r)
        left = (1 - r) * q[:, None, :] * mass
        right = r * q[::-1, None, :] * mass
        num += left * p[:2, None] + right * p[1::-1, None]
        den += left + right
    both = den > 0
    truth = num[both] / den[both]
    error = float(abs(truth - forecasts["updated"][both]).max())
    assert error <= 1e-10
    np.testing.assert_allclose(
        forecasts["updated"][:, 0, n == 0],
        forecasts["fixed"][:, 0, n == 0],
        atol=1e-12,
        rtol=0,
    )
    assert tuple(forecasts) == MODES
    return {
        "n": n,
        "tool": np.stack(list(forecasts.values())),
        "error": np.array(error),
    }


def prepare():
    data = build(noise.pairs.PATH, noise.full.trial.LOCK)
    fit = build(train.PATH, TRAIN)
    return data | {
        "trainingN": fit["n"],
        "trainingError": fit["error"],
        "train": np.array(TRAIN),
        "held": np.array(noise.full.trial.LOCK),
        "names": np.array(MODES),
    }


if __name__ == "__main__":
    torch.set_num_threads(1)
    doc = prepare()
    noise.pairs.base.save(doc, PATH)
    print(doc["error"], doc["trainingError"])
