"""Review selection, single-record corrections, late arrival and interval replay."""

import unittest

import numpy as np
import rtm_carry_online_current_review_verify as verify

trial = verify.trial
select = trial.select


class ReviewTests(unittest.TestCase):
    def test_first_crossing(self):
        v = np.zeros((5, 1, 9, 8))
        v[..., 3] = 0.6
        v[..., 5] = 1.0
        cut = np.full(5, 0.6)
        base = select.select(v, cut)
        np.testing.assert_array_equal(base[:6], 3)
        np.testing.assert_array_equal(base[6], -1)
        v[..., 4:] = 0
        np.testing.assert_array_equal(select.select(v, cut), base)
        v[..., 3] = 0.59
        np.testing.assert_array_equal(select.select(v, cut)[:5], -1)

    def test_weighted(self):
        v = np.ones((2, 9, 8))
        v[:, 0] = 0.0
        self.assertEqual(select.quantile(v, p=0.5), 0.0)
        self.assertEqual(select.quantile(v, p=0.85), 1.0)

    def test_late_and_multiple_errors(self):
        steps = np.array([[1, 2, 7, 9, 28, 35, 62, 63]])
        flips = np.array([[3, 64, 2, 0, 128]])
        choices = np.array([[[0, 6, 0, 3, -1]]])
        start, arrival, changed = trial.plan(choices, steps, flips)
        np.testing.assert_array_equal(start, [[[1, 62, 1, 9, 64]]])
        np.testing.assert_array_equal(arrival, [[[3, 64, 64, 64, 64]]])
        np.testing.assert_array_equal(changed, [[[2, 64, 2, 0, 128]]])
        bits = np.zeros(8, int)
        np.testing.assert_array_equal(
            verify.corrected(bits, 3, 0), [0, 1, 0, 0, 0, 0, 0, 0]
        )
        np.testing.assert_array_equal(bits, 0)

    def test_preserve_past(self):
        steps = np.array([[1, 2, 7, 9, 28, 35, 62, 63]])
        flips = np.array([[3, 64, 2]])
        idx = np.zeros((1, 3, 9), int)
        idx[0, 0, 1] = 1
        idx[0, 1, 7] = 2
        pred = np.broadcast_to(np.arange(3)[None, :, None], (4, 3, 64))
        choices = np.array([[[0, 6, 0]]])
        result = trial.apply(pred, idx, choices, steps, flips)["forecast"]
        np.testing.assert_array_equal(result[:, 0, 0, 0, :3], 0)
        np.testing.assert_array_equal(result[:, 0, 0, 0, 3:], 1)
        np.testing.assert_array_equal(result[:, 0, 0, 1:], 0)

    def test_independent_intervals(self):
        rng = np.random.default_rng(2148)
        x = rng.normal(size=(4, 3, 8, 2))
        x[-1] = 0.0
        q = rng.random((3, 8))
        ts = np.broadcast_to([1, 2, 7, 9, 28, 35, 62, 63], (3, 8))
        stats = np.broadcast_to([0.5, 0.3, 0.45], (3, 64, 3))
        pred = trial.path_forecasts(x, q, stats, ts)
        np.testing.assert_allclose(
            pred, verify.reconstruct(x, q, stats, ts), rtol=0, atol=1e-14
        )
        np.testing.assert_array_equal(pred[..., 0], 0.45)
