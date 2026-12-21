import unittest

import numpy as np
import rtm_repair_tagbank_score as s


class Scores(unittest.TestCase):
    def setUp(self):
        self.index = np.array(list(np.ndindex(8, 2, 2, 4)))[:, :3]
        self.choice = np.zeros((2, 6, 11, 128))
        self.correct = 1 - 2 * self.index[:, 2]
        self.choice[:, 0, 2] = self.correct
        self.choice[:, 1, 2] = -self.correct

    def test_reference_budget(self):
        self.choice[:, 0, 10] = self.correct
        out = s.evaluate(self.choice, np.zeros((2, 128)), self.index, np.ones(2, bool))
        np.testing.assert_array_equal(out["both"], [True, True, False, True, True])
        np.testing.assert_allclose(out["repair"][0, :, 2], [1, 0.5, 0, 0.5])

    def test_leave(self):
        self.choice[:, 0, 2, 16:] = 0
        out = s.evaluate(self.choice, np.zeros((2, 128)), self.index, np.ones(2, bool))
        self.assertTrue((out["delta"] > 0.03).all())
        self.assertFalse(out["both"].any())

    def test_restoration(self):
        out = s.evaluate(
            self.choice, np.zeros((2, 128)), self.index, np.array([True, False])
        )
        self.assertFalse(out["both"].any())
        self.assertTrue(out["accepted"][0].all())
