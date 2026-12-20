import unittest

import numpy as np
import rtm_carry_online_budget_confirmation_source_groups as trial


class GroupsTest(unittest.TestCase):
    def test_score_identity_and_paired_gate(self):
        p = np.full((3, 3, 4, 4, 64, 3, 3), 0.2)
        p[..., 0] = np.array(trial.old.PRIORS)[:, None, None, None, None, None]
        p[..., :2, 0] += 0.025
        p[..., 2] = 0.3
        p[2, 1, :, :, :5, 1, 0] = 0.8
        scores = trial.evaluate(p, np.tile([0.2, 0.3], (4, 1)), 0.01)
        doc, flags = trial.summarize(p, scores)
        self.assertTrue(doc["better"])
        self.assertFalse(doc["betterThan64"])
        self.assertEqual(doc["counts"][2][1], [64, 59])
        self.assertFalse(flags[2, 1, 4, 1])
        scores[0, 1, 0, 0, 2, 2, 0] += 0.1
        with self.assertRaises(AssertionError):
            trial.summarize(p, scores)

    def test_per_draw_checks(self):
        p = np.zeros((3, 3, 4, 4, 64, 3, 3))
        p[..., 0] = 0.5
        p[..., 1] = 0.18
        p[..., 2] = 0.28
        p[1, 0, 0, 0, 1, 1, 2] = 0.18
        scores = trial.evaluate(p, np.tile([0.2, 0.3], (4, 1)), 0.0015)
        self.assertEqual(scores[1, 0, 0, 0, 1, 1, 2], 0.0)
        self.assertEqual(scores[1, 0, 0, 0, 1, 2, 2], 1.0)
