import unittest

import numpy as np
import rtm_repair_slotrepeat_data as data
import rtm_repair_slotrepeat_policy as policy
import rtm_repair_slotrepeat_score as score
import rtm_repair_slottrust_policy as trust


class Repeat(unittest.TestCase):
    def test_matched_reliability(self):
        choices = np.random.default_rng(6924).choice([-1, 1], size=(10, 2, 2, 64, 4))
        choices[:, :, 1] = choices[:, :, 0]
        choices[3] = choices[0]
        acc = np.array([[0.68, 0.74, 0.31], [0.5, 0.5, 0.5], [0.69, 0.73, 0.47]])
        lex = np.tile([-1, 1, 0, 0], 16)
        p, a = policy.gate(choices, lex, acc, 0.8, trust.relation())
        for x in (p, a):
            np.testing.assert_array_equal(x[0], x[3])
        self.assertEqual(a.shape, (5, 2, 2, 2, 4, 2, 21, 64))

    def test_frozen_threshold_and_deletions(self):
        pair, _, _, version = data.keys()
        previous = np.full((2, 10, 2, 3, 4, 64), 0.6)
        current = np.full((2, 5, 2, 2, 3, 3, 64), 0.6)
        current[:, 0, 0] = 0.63
        ok = np.ones(2, dtype=bool)
        s = score.screen(previous, current, pair, version, ok)
        self.assertTrue(s["unique"].all())
        current[:, 3] = 0.63
        s = score.screen(previous, current, pair, version, ok)
        self.assertTrue(s["replicated"].all())
        self.assertFalse(s["unique"].any())
        current[:, 0, 0, ..., version >= 2] = 0.599
        s = score.screen(previous, current, pair, version, ok)
        self.assertTrue((s["gain"] > 0.01).all())
        self.assertFalse(s["replicated"].any())

    def test_leaveout_requires_other_tasks(self):
        pair, _, _, version = data.keys()
        previous = np.full((2, 10, 2, 3, 4, 64), 0.6)
        current = np.full((2, 5, 2, 2, 3, 3, 64), 0.6)
        current[:, 0, 0, ..., (pair == 3).any(-1)] = 0.7
        s = score.screen(previous, current, pair, version, np.ones(2, dtype=bool))
        self.assertTrue(s["replicated"].all())
        self.assertFalse(s["unique"].any())
        np.testing.assert_allclose(s["leave"][3], 0, atol=1e-12)
