"""R2147. Freeze the first worthwhile verification without accessing the original bits."""

import sys

import numpy as np
import rtm_carry_online_current_review_read as read
import torch

model = read.model
PATH = read.PATH.with_name("rtm-autoresearch-2147-review-selection.npz")
POLICIES = (*read.NAMES, "error", "fourth", "none")
WEIGHT = model.inputs.old.data.WEIGHT


def value(x, q, s):
    # The filter gives p(error | delivered bit) and p(other bit | earlier prefix).
    # The latter centers the two writes and is not the former.
    error = x[:, :, 0, 0, 5]
    diff = np.tanh(s[..., 0] - s[..., 1])
    delta = np.expm1(np.stack([q * diff, -(1 - q) * diff], axis=-1))
    p = x[..., 0, 7]
    z = x[..., 1, 1]
    b = x[..., 1, 5]
    forecast = (p + delta * z * b) / (1 + delta * z)
    assert 0 <= error.min() <= error.max() <= 1 + 1e-12
    assert forecast.min() >= -1e-12 and forecast.max() <= 1 + 1e-12
    return np.concatenate(
        [error * (forecast[..., 0] - forecast[..., 1]) ** 2, error[None]]
    )


def quantile(values, p=0.85):
    assert values.shape[1:] == (9, 8) and np.isfinite(values).all()
    w = np.broadcast_to(WEIGHT[None, :, None], values.shape)
    order = values.ravel().argsort()
    cdf = np.cumsum(w.ravel()[order])
    return values.ravel()[order[np.searchsorted(cdf, p * cdf[-1])]]


def select(values, cuts):
    hits = values >= cuts[:, None, None, None]
    first = np.where(hits.any(-1), hits.argmax(-1), -1)
    fixed = np.full_like(first[0], 3)
    return np.stack([*first, fixed, np.full_like(fixed, -1)])


def validate_policy(choices, values, flips, names=POLICIES):
    assert choices.shape == (len(names), len(flips), 9)
    assert choices.min() >= -1 and choices.max() <= 7
    for j in range(8):
        prefix = flips % (1 << (j + 1))
        decisions = np.where((choices >= 0) & (choices <= j), choices, -1)
        for r in range(1, 9):
            same = prefix[:, :r] == prefix[:, r : r + 1]
            idx = np.flatnonzero(same.any(1))
            ref = same[idx].argmax(1)
            np.testing.assert_array_equal(decisions[:, idx, r], decisions[:, idx, ref])
            np.testing.assert_allclose(
                values[:, idx, r, j], values[:, idx, ref, j], rtol=0, atol=1e-12
            )


def verify_pair(x, s, weights):
    flat = torch.from_numpy(x.reshape(-1, 2, 8))
    z = model.write(flat, torch.from_numpy(weights["direct"]))
    a = z[..., 0] * z[..., 1]
    d = a[:, ::2] - a[:, 1::2]
    mlp = model.read(None, flat, torch.from_numpy(weights["mlp"]), "mlp")
    for t, h in zip((d[:, 3] - d.mean(-1), mlp), s[1:3], strict=True):
        np.testing.assert_allclose(t.numpy().reshape(h.shape), h, rtol=0, atol=1e-10)


def load(lock):
    assert (
        model.sha(read.PATH) == lock
        and model.sha(read.pair.WEIGHTS) == read.repair.WEIGHT
    )
    with np.load(read.PATH) as f:
        assert model.sha(read.inputs.PATH) == str(f["source"])
        assert (
            tuple(f["names"]) == read.NAMES and str(f["weights"]) == read.repair.WEIGHT
        )
        np.testing.assert_array_equal(f["ordinary"], [6, 0])
        assert f["checks"].shape == (6,) and abs(f["checks"]).max() < 1e-8
        with np.load(read.inputs.PATH) as g, np.load(read.pair.WEIGHTS) as w:
            assert str(g["source"]) == read.inputs.twin.prior.trace.trial.prior.LOCK
            sets = []
            for key, n in (("", 128), ("test_", 384)):
                x, q, idx = (g[key + k] for k in ("x", "q", "idx"))
                s = f[key + "scores"]
                assert s.shape == (4, len(x), 8, 2) and np.isfinite(s).all()
                assert abs(s[-1]).max() < 1e-10 and idx.shape[:2] == (n, 9)
                verify_pair(x, s, w)
                # Restrict the selector to delivered paths, before any repair.
                obs = idx[:, :, 0].reshape(-1)
                scores = value(x[obs], q[obs], s[:, obs]).reshape(5, n, 9, 8)
                sets.append(scores)
            return *sets, g["test_flips"]


def prepare(lock):
    train, test, flips = load(lock)
    cuts = np.array([quantile(row) for row in train])
    choices = select(test, cuts)
    validate_policy(choices, test, flips)
    return {
        "source": np.array(lock),
        "policies": np.array(POLICIES),
        "cuts": cuts,
        "choices": choices,
        "train": train,
        "values": test,
    }


if __name__ == "__main__":
    torch.set_num_threads(1)
    model.save(PATH, prepare(sys.argv[1]))
