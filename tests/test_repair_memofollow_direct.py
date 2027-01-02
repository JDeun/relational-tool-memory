"""Synthetic profile tests with independently shuffled histories and states."""

import unittest

import numpy as np
from rtm_repair_memofollow_direct import NAMES, direct


def fixture():
    rng = np.random.default_rng(417)
    states = np.stack([rng.permutation(8) for _ in range(256)])
    main, partner = rng.integers(2, size=(2, 256, 8))
    bits = np.stack(
        (main, main ^ (states // 2 % 2), partner, partner ^ (states % 2), states // 4),
        axis=-1,
    )
    labels = rng.integers(2, size=(128, 8))
    train = np.take_along_axis(labels, states[:128], axis=1)
    emb = rng.normal(size=(256, 12))
    return emb, bits, train, states, 2 * labels - 1


class DirectProfileTest(unittest.TestCase):
    def test_known_profiles_in_test_order(self):
        _, bits, train, states, profile = fixture()
        emb = np.tile(np.eye(128, dtype=np.float32), (2, 1))
        margins = direct(emb, bits.astype(np.uint8), train.astype(np.uint8))
        self.assertEqual(margins.shape, (128, 8, len(NAMES)))
        self.assertEqual(margins.dtype, np.float64)
        self.assertEqual(len(set(NAMES)), len(NAMES))
        expected = np.take_along_axis(profile, states[128:], axis=1)
        for name in ("centerNearest", "rawNearest"):
            np.testing.assert_array_equal(margins[..., NAMES.index(name)], expected)
        np.testing.assert_allclose(
            margins[..., NAMES.index("rawRidge01")], expected / 1.1
        )

    def test_training_rows_and_each_state_order_are_exchangeable(self):
        emb, bits, train, _, _ = fixture()
        original = direct(emb, bits, train)
        rng = np.random.default_rng(779)
        perm = rng.permutation(128)
        all_rows = np.r_[perm, 128 + np.arange(128)]
        shuffled = direct(emb[all_rows], bits[all_rows], train[perm])
        np.testing.assert_allclose(shuffled, original, atol=1e-12, rtol=0)
        order = np.stack([rng.permutation(8) for _ in range(256)])
        perm_bits = np.take_along_axis(bits, order[..., None], axis=1)
        perm_train = np.take_along_axis(train, order[:128], axis=1)
        expected = np.take_along_axis(original, order[128:, :, None], axis=1)
        np.testing.assert_array_equal(direct(emb, perm_bits, perm_train), expected)
        # Changing old and new approvals together preserves both XORs.
        bits[:, :, :4] ^= 1
        np.testing.assert_array_equal(direct(emb, bits, train), original)

    def test_primal_ridge_and_explicit_kernel(self):
        emb, bits, train, states, profile = fixture()
        x = emb / np.linalg.norm(emb, axis=1, keepdims=True)
        x -= x[:128].mean(0)
        x /= np.linalg.norm(x, axis=1, keepdims=True)
        gram = x[:128].T @ x[:128]
        coef = np.linalg.solve(gram + 0.1 * np.eye(12), x[:128].T @ profile)
        primal = x[128:] @ coef
        square = ((x[:, None, :] - x[None, :128, :]) ** 2).sum(-1)
        kernel = np.exp(-2 * square)
        nonlinear = kernel[128:] @ np.linalg.solve(
            kernel[:128] + 0.1 * np.eye(128), profile
        )
        result = direct(emb, bits, train)
        for name, estimate in (("centerRidge01", primal), ("centerRbf4", nonlinear)):
            expected = np.take_along_axis(estimate, states[128:], axis=1)
            np.testing.assert_allclose(
                result[..., NAMES.index(name)], expected, atol=1e-12
            )

    def test_ties_and_no_holdout_fitting(self):
        emb, bits, train, _, _ = fixture()
        expected = direct(emb, bits, train)
        emb[-1] = 1e300
        np.testing.assert_array_equal(direct(emb, bits, train)[:-1], expected[:-1])
        emb[:] = 0
        train[:64] = 1
        train[64:] = 0
        np.testing.assert_array_equal(direct(emb, bits, train), 0)
        emb[:, 0] = 1
        train[64:96] = 1
        result = direct(emb, bits, train)
        for name in ("centerNearest", "centerTop5", "rawNearest", "rawTop5"):
            np.testing.assert_allclose(result[..., NAMES.index(name)], 0.5)

    def test_invalid_grids_and_labels(self):
        emb, bits, train, _, _ = fixture()
        for x, b, y in (
            (emb[:255], bits, train),
            (emb[:, :0], bits, train),
            (emb.astype(int), bits, train),
            (emb, bits[:128], train),
            (emb, bits.astype(float), train),
            (emb, bits, train + 1),
            (emb, bits, np.tile(train, (2, 1))),
        ):
            with self.assertRaises(ValueError):
                direct(x, b, y)
        bits[-1, 0] = bits[-1, 1]
        with self.assertRaisesRegex(ValueError, "canonical"):
            direct(emb, bits, train)
        emb[0, 0] = np.nan
        with self.assertRaisesRegex(ValueError, "finite"):
            direct(emb, bits, train)
