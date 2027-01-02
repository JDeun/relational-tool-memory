"""R945–946. Verify information timing and invariance to irrelevant cause weights."""

import unittest

import numpy as np
import rtm_twin_selection_score as score

test = score.test


class OpportunityTests(unittest.TestCase):
    def test_thresholds(self):
        values = np.random.default_rng(94601).uniform(size=(128, 8))
        np.testing.assert_array_equal(test.price(values), test.p.opportunity(values))
        high = np.zeros((128, 32))
        high[:, -2:] = 1.0
        prices = test.price(high)
        np.testing.assert_array_equal(prices[:30, 2], np.ones(30))
        np.testing.assert_array_equal(prices[:31, 1], np.ones(31))

    def test_contrast_uses_active_mass(self):
        for a in (0.1, 0.3, 0.45):
            law = np.zeros((3, 2, 2))
            law[0, 0, 0] = 0.5
            law[1, 0, 0] = a
            law[2, 1, 1] = 0.5 - a
            self.assertEqual(test.metrics(law)["contrast"], 0.5)
            law[0, 0, 0] += a
            law[1, 0, 0] = 0.0
            self.assertEqual(test.metrics(law)["contrast"], 0.0)

    def test_unseen_action_rejected(self):
        steps = np.broadcast_to([7, 22], (4, 2, 16, 2)).copy()
        replies = np.zeros_like(steps)
        self.assertTrue((score.first_difference(steps, replies) == 64).all())
        steps[0, 1, 0, 1] = 24
        with self.assertRaises(AssertionError):
            score.first_difference(steps, replies)
        replies[0, 1, 0, 0] = 1
        self.assertEqual(score.first_difference(steps, replies)[0, 0], 7)

    def test_no_inspection_and_unchanged(self):
        steps = np.broadcast_to(np.arange(1, 64, 2), (4, 2, 16, 32))
        phase = np.zeros((4, 2, 16, 64), int)
        phase[:, 0, :, 4:9] = 1
        phase[:, 1, :, 4:9] = 2
        y = (phase == 2).astype(int)
        replies = np.zeros_like(steps)
        replies[:, 0, :, 3] = 1
        result = test.opportunity.reach(y, phase, steps, replies, np.full((4, 16), 64))[
            "rows"
        ]["all"]
        self.assertEqual(result["noInspection"], 64)
        self.assertEqual(result["sameReply"], 128)
        self.assertAlmostEqual(result["thirtyTwo"]["coverage"], 0.4)
