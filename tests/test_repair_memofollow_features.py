"""Synthetic R8167 projection, leave-one-out and direct parity checks."""

import unittest

import numpy as np
from rtm_repair_memofollow_direct import NAMES, direct
from rtm_repair_memofollow_features import basis, coefficients


def fixture():
    rng = np.random.default_rng(173)
    state = np.stack([rng.permutation(8) for _ in range(256)])
    main, partner, amount = (state // 2) % 2, state % 2, state // 4
    a, b = rng.integers(2, size=(2, 256, 8))
    bits = np.stack((a, a ^ main, b, b ^ partner, amount), -1).astype(np.uint8)
    kinds = rng.permutation(128) % 8
    labels = np.stack(
        (
            amount,
            1 - amount,
            main,
            1 - main,
            partner,
            1 - partner,
            1 - (main ^ partner),
            main ^ partner,
        ),
        -1,
    )
    train = labels[np.arange(128), :, kinds].astype(np.uint8)
    projected = np.eye(4)[kinds // 2] * np.where(kinds % 2, -1.0, 1.0)[:, None]
    return rng.normal(size=(256, 23)), bits, train, projected


class TestFollowFeatures(unittest.TestCase):
    def test_basis_projection_and_signs(self):
        _, bits, train, expected = fixture()
        x = basis(bits)
        self.assertEqual(x.shape, (256, 8, 4))
        self.assertEqual(x.dtype, np.float64)
        np.testing.assert_array_equal(
            x.transpose(0, 2, 1) @ x, np.tile(8 * np.eye(4), (256, 1, 1))
        )
        np.testing.assert_array_equal(
            (x[:128] * (2.0 * train[..., None] - 1)).mean(1), expected
        )
        bits[:, :, :4] ^= 1
        np.testing.assert_array_equal(basis(bits), x)

    def test_leave_out_own_labels_exactly(self):
        emb, bits, train, _ = fixture()
        predicted = coefficients(emb, bits, train)
        self.assertEqual(predicted.shape, (256, 4))
        self.assertEqual(predicted.dtype, np.float64)
        for row in (0, 59, 127):
            perturbed = train.copy()
            perturbed[row] ^= 1
            other = coefficients(emb, bits, perturbed)
            np.testing.assert_array_equal(other[row], predicted[row])
            self.assertGreater(abs(other - predicted).max(), 1e-4)

    def test_press_against_refit(self):
        emb, bits, train, y = fixture()
        predicted = coefficients(emb, bits, train)
        x = emb / np.linalg.norm(emb, axis=1, keepdims=True)
        x -= x[:128].mean(0)
        x /= np.linalg.norm(x, axis=1, keepdims=True)
        # Refit the primal system each time, keeping all 128 unlabeled
        # training vectors in the centering mean.
        for row in (0, 63, 95, 127, 128, 255):
            keep = np.arange(128) != row
            design = x[:128][keep]
            weights = np.linalg.solve(
                design.T @ design + 0.1 * np.eye(x.shape[1]), design.T @ y[keep]
            )
            np.testing.assert_allclose(
                predicted[row], x[row] @ weights, rtol=0, atol=1e-12
            )

    def test_direct_agreement_and_no_test_centering(self):
        emb, bits, train, _ = fixture()
        for dtype in (np.float32, np.float64):
            x = emb.astype(dtype)
            coeff = coefficients(x, bits, train)
            margin = (basis(bits)[128:] * coeff[128:, None, :]).sum(-1)
            expected = direct(x, bits, train)[..., NAMES.index("centerRidge01")]
            np.testing.assert_allclose(margin, expected, rtol=0, atol=1e-12)
            x[-1] *= -1
            np.testing.assert_array_equal(coeff[:-1], coefficients(x, bits, train)[:-1])
        np.testing.assert_array_equal(coefficients(emb * 0, bits, train), 0.0)

    def test_reject_missing_states_and_extra_labels(self):
        emb, bits, train, _ = fixture()
        with self.assertRaises(ValueError):
            coefficients(emb, bits, np.tile(train, (2, 1)))
        with self.assertRaises(ValueError):
            coefficients(emb, bits, train + 1)
        with self.assertRaises(ValueError):
            coefficients(emb * np.nan, bits, train)
        bits[0, 0] = bits[0, 1]
        with self.assertRaises(ValueError):
            basis(bits)
