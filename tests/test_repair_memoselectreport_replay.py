"""Analytical controls for matching source log odds against selector margins."""

import unittest

import numpy as np
from rtm_repair_memoselectreport_replay import replay


class SelectReportReplayTest(unittest.TestCase):
    def test_shape_normalization_and_constant_policies(self):
        gap = np.tile(np.linspace(0, 10, 128), (2, 1))
        result = replay(gap)
        self.assertEqual(result.dtype, np.float64)
        self.assertEqual(result.shape, (2, 2, 128, 6, 3))
        self.assertTrue((result >= 0).all())
        np.testing.assert_allclose(result.sum(axis=-1), 1, atol=1e-15, rtol=0)
        for policy, expected in ((3, [0, 0.5, 0.5]), (4, [1, 0, 0])):
            np.testing.assert_array_equal(
                result[..., policy, :], np.broadcast_to(expected, (2, 2, 128, 3))
            )
        # A smaller gap cannot reduce the probability of using a report.
        skip = result[..., :2, 0]
        self.assertTrue((np.diff(skip, axis=2) >= 0).all())
        self.assertTrue((skip[..., 0] >= skip[..., 1]).all())
        np.testing.assert_array_equal(result[:, :, 0, 0], result[:, :, 0, 5])
        np.testing.assert_array_equal(result[:, :, 0, 1], result[:, :, 0, 5])
        np.testing.assert_array_equal(result[:, :, -1, :2, 0], 1)

    def test_independent_regime_log_odds_and_strict_cutoffs(self):
        # Past audits give no information after an independent redraw. The
        # current audit and report agree on correctness with probability .82.
        cutoff = np.log(0.82 / 0.18)
        gap = np.zeros((2, 128))
        gap[0, :4] = cutoff + np.array([-2e-12, -0.5e-12, 0, 1e-9])
        gap[1] = 4 * gap[0]
        result = replay(gap)[1]
        accept = [0, 0.82, 0.18]
        skip = [1, 0, 0]
        np.testing.assert_array_equal(result[0, :4, 0], [accept, skip, skip, skip])
        np.testing.assert_array_equal(result[1, :4, 1], [accept, skip, skip, skip])
        np.testing.assert_array_equal(result[1, :4, 0], [skip] * 4)
        np.testing.assert_array_equal(result[0, :4, 1], [accept] * 4)
        for k in (2, 5):
            np.testing.assert_array_equal(
                result[:, :, k], np.broadcast_to(accept, (2, 128, 3))
            )

    def test_rare_switch_with_independent_binomial_formula(self):
        # Summarize three old successes by their count instead of their order.
        draws = (1, 3, 3, 1)
        expected = np.zeros((2, 3))
        for k, ways in enumerate(draws):
            prior_good = 0.5 * ways * 0.9**k * 0.1 ** (3 - k)
            prior_bad = 0.5 * ways * 0.1**k * 0.9 ** (3 - k)
            good = 0.98 * prior_good + 0.02 * prior_bad
            bad = 0.02 * prior_good + 0.98 * prior_bad
            for current in (0, 1):
                q = 0.9 if current else 0.1
                correct = good * q * 0.9 + bad * (1 - q) * 0.1
                wrong = good * q * 0.1 + bad * (1 - q) * 0.9
                # 70/30 uses strict audit majorities here. With no gap,
                # a two-two tie is broken by the freshest audit.
                for i in (0, 1):
                    if i == 0 and k + current == 2:
                        expected[i, 0] += correct + wrong
                    else:
                        expected[i, 1:] += (max(correct, wrong), min(correct, wrong))
        actual = replay(np.zeros((2, 128)))[0, 0, 0]
        np.testing.assert_allclose(actual[[2, 5]], expected, atol=1e-15, rtol=0)
        self.assertGreater(actual[2, 0], actual[5, 0])

    def test_reject_malformed_gaps(self):
        gap = np.ones((2, 128))
        for invalid in (
            gap.T,
            gap.astype(np.float32),
            gap * np.nan,
            gap * np.inf,
            -gap,
        ):
            with self.assertRaises(ValueError):
                replay(invalid)
