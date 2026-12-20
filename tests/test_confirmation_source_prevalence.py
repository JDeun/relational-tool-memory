import unittest

import numpy as np
import rtm_carry_online_budget_confirmation_source_prevalence as trial


class RegimeTest(unittest.TestCase):
    def test_require_every_prevalence(self):
        scores = np.full((3, 3, 4, 4, 64, 7, 3), 0.25)
        scores[..., 0, :2] = 0.24
        base = np.full((3, 3, 4, 4, 3), 0.25)
        freq = np.full((3, 3, 4, 4, 64, 3), 0.25)
        scores[2, 1, 0, 3, :4, 0, 1] = 0.252
        freq[2, 1, :, :, 4, 0] = 0.239
        d, v = trial.qualify(scores, base, base, freq)
        self.assertTrue(d["transfer"])
        self.assertFalse(d["unique"])
        self.assertEqual(d["counts"][2][1], [64, 60, 60, 59])
        self.assertTrue(v["flags"][0].all())
        scores[2, 1, 1, 3, 4, 0, 0] = 0.2512
        self.assertFalse(trial.qualify(scores, base, base, freq)[0]["transfer"])

    def test_class_prior_only(self):
        laws, q = trial.make_laws(np.array([0.2, 0.4]))
        np.testing.assert_allclose(q[-1], [0.175, 0.425])
        np.testing.assert_allclose(laws[2, ..., 1], 1.6 * laws[0, ..., 1], atol=1e-14)
        np.testing.assert_allclose(laws[1, ..., 1], 0.4 * laws[0, ..., 1], atol=1e-14)
        np.testing.assert_allclose(laws[2, ..., 0], 0.4 * laws[0, ..., 0], atol=1e-14)
