"""Synthetic upper bounds from posterior means and complementary outcomes."""

import unittest

import numpy as np
import rtm_repair_memopersistlimit_verify as verifier
from test_repair_memopersistcal_verify import RATES, _law


def _oracle(accuracy):
    mass = np.stack([np.outer(_law(a), _law(b)) for a, b in RATES])
    pooled = accuracy.mean(1)
    audit = np.zeros((2, accuracy.shape[3]))
    for i, j in np.ndindex(13, 13):
        weight = mass[:, i, j]
        posterior = weight / weight.sum()
        value = (pooled * posterior[:, None, None]).sum(1)
        audit += weight.mean() * value.max(-1)
    return np.stack((audit, pooled.max(-1).mean(1), accuracy.max(-1).mean((1, 2))), 1)


def _example(v):
    def endpoint(h):
        diff = v[:, :, :, :, h, 0] - v[:, :, :, :, 1 - h, 1]
        return 0.5 + diff.mean(3).transpose(0, 2, 3, 1) / 4

    c, d = endpoint(0), endpoint(1)
    acc = np.stack([(1 - a - b) * c + (a - b) * d + b for a, b in RATES], axis=2)
    pair = np.stack([acc[..., 0, :] - acc[..., m, :] for m in (8, 1, 6)], axis=3)
    return (
        {"vote": v},
        {"rates": RATES, "accuracy": acc},
        {"upper": _oracle(acc), "shared": _oracle(pair)},
    )


class TestPersistLimit(unittest.TestCase):
    def test_random_panels(self):
        v = np.random.default_rng(7944).integers(
            -1, 2, (2, 3, 64, 2, 2, 2, 9), dtype=np.int8
        )
        out = verifier.verify(*_example(v))
        self.assertTrue((np.diff(out["upper"], axis=1) >= -1e-12).all())
        self.assertTrue((np.diff(out["shared"], axis=1) >= -1e-12).all())

    def test_shared_profile_and_negative_gap(self):
        v = np.zeros((2, 3, 64, 2, 2, 2, 9), np.int8)
        old = 1 - 2 * np.arange(2)[:, None]
        new = 1 - 2 * np.arange(2)
        v[:, 0, ..., 0] = new
        v[:, 2, ..., 0] = old
        v[:, 0, ..., 1] = old
        v[:, 2, ..., 1] = new
        v[..., 8] = v[..., 0]
        v[1, ..., 0] = 0
        v[1, ..., 6] = old
        out = verifier.verify(*_example(v))
        upper = out["upper"]
        shared = out["shared"]
        np.testing.assert_allclose(upper[0, :, 0], upper[0, :, 1])
        np.testing.assert_allclose(shared[0, :, 0], 0)
        np.testing.assert_allclose(shared[0, 1:, 1], 0.22)
        np.testing.assert_allclose(shared[1, :, 2], -0.29)
        self.assertLess(shared[0, 0, 1], shared[0, 1, 1])

    def test_tool_information_and_corruption(self):
        v = np.zeros((2, 3, 64, 2, 2, 2, 9), np.int8)
        v[:, 0, ::2, ..., 0] = 1 - 2 * np.arange(2)
        v[:, 2, 1::2, ..., 0] = 1 - 2 * np.arange(2)
        z, x, y = _example(v)
        out = verifier.verify(z, x, y)
        np.testing.assert_allclose(out["upper"][0, :, 0], [0.645, 0.645, 0.79])
        with self.assertRaisesRegex(AssertionError, "shared"):
            verifier.verify(z, x, {**y, "shared": y["shared"] + 0.01})
        with self.assertRaisesRegex(AssertionError, "accuracy"):
            verifier.verify(z, {**x, "accuracy": x["accuracy"] + 0.01}, y)
