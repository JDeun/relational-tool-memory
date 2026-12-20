import unittest

import numpy as np
from rtm_carry_online_budget_confirmation_source_order_partial_stats import bootstrap


class PartialBootstrap(unittest.TestCase):
    def test_against_direct_paired_resampling(self):
        loss = np.random.default_rng(74).random((4, 7, 2, 3, 7))
        loss += np.arange(4)[:, None, None, None, None] * np.arange(7)
        # Cross a chunk boundary and check the default seed as well.
        for draws, seed in [(259, 123), (5000, 571800)]:
            if seed == 571800:
                estimate, bounds = bootstrap(loss)
            else:
                estimate, bounds = bootstrap(loss, draws, seed)
            indices = np.random.default_rng(seed).integers(7, size=(draws, 4, 7))
            sampled = loss[np.arange(4)[None, :, None], indices]
            resampled = sampled.mean(axis=(1, 2))
            values = resampled[..., 1:] - resampled[..., :1]
            reference = np.percentile(values, [2.5, 97.5], axis=0)
            expected = loss.mean(axis=(0, 1))
            self.assertEqual(estimate.shape, (2, 3, 6))
            self.assertEqual(bounds.shape, (2, 3, 6, 2))
            np.testing.assert_allclose(
                estimate, expected[..., 1:] - expected[..., :1], atol=1e-14, rtol=0
            )
            np.testing.assert_allclose(
                bounds, np.moveaxis(reference, 0, -1), atol=1e-14, rtol=0
            )

    def test_shared_noise_cancels_and_conditions_are_equally_weighted(self):
        loss = np.zeros((4, 8, 2, 3, 7))
        loss += np.arange(8)[None, :, None, None, None]
        loss[0, ..., 1:] += np.arange(1, 7)
        loss[3, ..., 1] -= 2
        diff, bounds = bootstrap(loss, draws=30)
        expected = np.broadcast_to([-0.25, 0.5, 0.75, 1, 1.25, 1.5], diff.shape)
        np.testing.assert_array_equal(diff, expected)
        np.testing.assert_array_equal(bounds[..., 0], expected)
        np.testing.assert_array_equal(bounds[..., 1], expected)

    def test_single_block_and_single_draw(self):
        loss = np.arange(4 * 2 * 3 * 7, dtype=np.float32).reshape(4, 1, 2, 3, 7)
        diff, bounds = bootstrap(loss, draws=np.int64(1), seed=0)
        self.assertEqual(diff.dtype, np.float64)
        np.testing.assert_array_equal(
            diff, np.broadcast_to(np.arange(1, 7), diff.shape)
        )
        np.testing.assert_array_equal(bounds[..., 0], diff)
        np.testing.assert_array_equal(bounds[..., 1], diff)

    def test_invalid_inputs(self):
        loss = np.zeros((4, 2, 2, 3, 7))
        for bad in [
            loss[0],
            loss[:3],
            loss[:, :0],
            loss[..., :-1],
            loss.astype(int),
            loss + np.nan,
        ]:
            with self.assertRaises(ValueError):
                bootstrap(bad)
        for draws, seed in [(0, 2), (1, -1), (1.2, 0), (True, 1), (1, False)]:
            with self.assertRaises(ValueError):
                bootstrap(loss, draws, seed)
