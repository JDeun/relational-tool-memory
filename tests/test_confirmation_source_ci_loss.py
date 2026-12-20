import unittest

import numpy as np
import rtm_carry_online_budget_confirmation_source_ci_loss as ci


class CILoss(unittest.TestCase):
    def test_probe_gain_equals_expected_reduction_in_brier(self):
        p = np.array([[0.4, 0.3, 0.3], [0, 0.5, 0.5], [1, 0, 0], [0.25, 0, 0.75]])
        initial, gain, posterior = ci.forecast(p)
        np.testing.assert_array_equal(initial, p[:, 2])
        np.testing.assert_allclose(posterior, [0.5, 0.5, 0, 1])
        for i, probs in enumerate(p):
            base = 0
            checked = 0
            for y, probability in enumerate(probs):
                observed = 0 if y == 0 else posterior[i]
                base += probability * (initial[i] - (y == 2)) ** 2
                checked += probability * (observed - (y == 2)) ** 2
            self.assertAlmostEqual(gain[i], base - checked, places=14)
        np.testing.assert_array_equal(ci.actions(p), [True, False, False, True])

    def test_strict_price_tie_and_impossible_event(self):
        c = np.sqrt(0.02) + np.array([-1e-9, 0, 1e-9])
        p = np.column_stack((np.full(3, 0.5), 0.5 - c, c))
        np.testing.assert_array_equal(ci.actions(p), [False, False, True])
        output = ci.score([[1, 0, 0]], [2])
        np.testing.assert_array_equal(output, [[1, 1, 1, 0, 0, 0]])

    def test_arbitrary_axes_and_no_unobserved_outcome_link(self):
        p = np.array([[0.4, 0.3, 0.3], [0, 0.5, 0.5]])
        p = np.broadcast_to(p, (3, 4, 2, 3))
        scores = ci.score(p, np.arange(3))
        self.assertEqual(scores.shape, (3, 4, 2, 6))
        self.assertEqual(scores.dtype, np.float64)
        self.assertEqual(
            ci.FIELDS, ("loss", "before", "after", "ask", "top", "prediction")
        )
        np.testing.assert_allclose(
            scores[:, 0, 0],
            [
                [0.02, 0.09, 0, 1, 1, 0],
                [0.27, 0.09, 0.25, 1, 0, 0.5],
                [0.27, 0.49, 0.25, 1, 1, 0.5],
            ],
        )
        np.testing.assert_array_equal(scores[..., 3], ci.actions(p))
        np.testing.assert_array_equal(scores[:, :, 1, 5], 0.5)
        np.testing.assert_array_equal(scores[:, :, 1, 0], 0.25)
        np.testing.assert_array_equal(scores[:, 0, 1, 4], [0, 0, 1])
        np.testing.assert_array_equal(scores[:, 3], scores[:, 0])
        np.testing.assert_array_equal(
            ci.score(p[:, 0, 0], np.arange(3)), scores[:, 0, 0]
        )

    def test_reject_invalid_probability_and_label_inputs(self):
        for p in (
            [],
            [0, 1, 0],
            [[0, 1]],
            [[1.1, 0, -0.1]],
            [[0.2, 0.2, 0.2]],
            [[0, 0, np.inf]],
            [[np.nan, 0, 1]],
            [[0j, 1j, 0j]],
            np.zeros((0, 3)),
        ):
            with self.assertRaises(ValueError):
                ci.actions(p)
        for y in ([0.0], [3], [-1], [True], [], [1, 0], [[1]]):
            with self.assertRaises(ValueError):
                ci.score([[0, 0, 1]], y)


class CIBootstrap(unittest.TestCase):
    def test_paired_utc_hours_against_direct_row_concatenation(self):
        start = np.array([86401, 3599, 3600, 7199, 7200, 4, 100, 8, 9, 10800])
        rows = np.arange(len(start), dtype=np.float64) ** 2
        values = np.column_stack((rows, -rows, rows + 3, -rows + 3)).reshape(-1, 2, 2)
        groups = ([1, 5, 6, 7, 8], [2, 3], [4], [9], [0])
        draws = np.random.default_rng(17).integers(5, size=(601, 5))
        means = []
        for draw in draws:
            sampled = np.concatenate([groups[i] for i in draw])
            means.append(values[sampled].mean(axis=0))
        expected = np.moveaxis(np.percentile(means, [2.5, 97.5], axis=0), 0, -1)
        actual = ci.bootstrap(values, start, draws=601, seed=17)
        self.assertEqual(actual.shape, (2, 2, 2))
        np.testing.assert_allclose(actual, expected, atol=1e-13, rtol=0)
        np.testing.assert_allclose(actual[0, 0], -actual[0, 1, ::-1])
        np.testing.assert_allclose(ci.bootstrap(rows, start, 601, 17), actual[0, 0])

    def test_one_hour_and_invalid_inputs(self):
        np.testing.assert_array_equal(ci.bootstrap([3, -1], [12, 15]), [1, 1])
        for delta, start in (
            ([], []),
            (1, [0]),
            ([0], [0, 3]),
            ([0], [0.5]),
            ([0], [[1]]),
            ([np.nan], [0]),
            ([np.inf], [0]),
            ([1j], [0]),
            (np.zeros((3, 0)), [0, 1, 2]),
        ):
            with self.assertRaises(ValueError):
                ci.bootstrap(delta, start)
        for draws, seed in ((0, 3), (2.0, 3), (True, 3), (1, -1), (1, False)):
            with self.assertRaises(ValueError):
                ci.bootstrap([1], [0], draws, seed)
