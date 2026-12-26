import unittest

import numpy as np
import rtm_carry_online_budget_confirmation_source_frequency as frequency
import rtm_carry_online_budget_confirmation_source_prior_score as m
import rtm_carry_online_budget_confirmation_source_probe_score as probe


class PriorScore(unittest.TestCase):
    def test_each_fitted_pair_matches_population_policy(self):
        rng = np.random.default_rng(5653)
        p = rng.random((2, 3, 4))
        p[0, 0] = (0, 1, 0.5, 0.2)
        fitted = rng.uniform(0.01, 0.99, (*p.shape, 2))
        fitted[0, 0, 2] = [0.3, 0.3]
        actual, cost = [0.76, 0.13], 0.0015
        self.assertEqual(m.FIELDS, probe.FIELDS)
        for prevalence in (0, 0.36, 1):
            law = rng.random((5, 3, 2))
            law *= np.array([1 - prevalence, prevalence]) / law.sum((0, 1))
            got = m.evaluate(p, fitted, prevalence, actual, cost)
            self.assertEqual(got.shape, (*p.shape, 3))
            self.assertEqual(got.dtype, np.float64)
            for idx in np.ndindex(p.shape):
                ref = probe.evaluate(
                    law, np.full(5, p[idx]), fitted[idx], actual, cost, 1
                )
                np.testing.assert_allclose(got[idx], ref, atol=1e-14, rtol=0)

    def test_shared_and_broadcast_rates(self):
        draws = np.array([[[4, 1]], [[2, 3]], [[1, 0]]])
        args = 0.42, [0.18, 0.83], [0.29, 0.73], 0.003
        p, ref = frequency.evaluate(draws, *args)
        prevalence, fitted, actual, cost = args
        np.testing.assert_array_equal(
            m.evaluate(p, fitted, prevalence, actual, cost), ref
        )
        rates = np.array([[[0.18, 0.83]], [[0.6, 0.6]]])
        batch = m.evaluate(np.tile(p, (2, 1)), rates, prevalence, actual, cost)
        np.testing.assert_array_equal(batch[0], ref)
        np.testing.assert_array_equal(batch[1, :, 2], 0)
        np.testing.assert_array_equal(batch[1, :, 1], batch[0, :, 0])

    def test_decision_tie_and_true_rates_do_not_select_action(self):
        args = 0.5, [0.25, 0.75], 0.5, [0.25, 0.75]
        tie = m.evaluate(*args, 0.0625)
        self.assertEqual(tie.shape, (3,))
        np.testing.assert_array_equal(tie, [0.25, 0.25, 0])
        cost = np.nextafter(0.0625, 0)
        first = m.evaluate(*args, cost)
        second = m.evaluate(0.5, args[1], 0.13, [1, 0], cost)
        self.assertEqual(first[2], 1)
        self.assertEqual(first[2], second[2])
        self.assertLess(first[1], second[1])

    def test_invalid_inputs(self):
        args = [[0.1, 0.8], [0.2, 0.4], 0.8, [0.2, 0.3], 0.0015]
        for i, value in (
            (0, [-0.1, 1]),
            (0, np.nan),
            (1, [[0.1, 0.2]] * 3),
            (1, [0.4]),
            (1, [0.1, 1]),
            (1, [0, 0.3]),
            (1, [np.nan, 0.2]),
            (2, [0.1]),
            (2, 1.2),
            (3, [0.2]),
            (3, [0.1, np.nan]),
            (4, -0.1),
            (4, np.nan),
        ):
            trial = args.copy()
            trial[i] = value
            with self.subTest(i=i), self.assertRaises(ValueError):
                m.evaluate(*trial)


if __name__ == "__main__":
    unittest.main()
