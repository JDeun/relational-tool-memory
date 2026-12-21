import unittest

import numpy as np
import rtm_repair_gaugefix_score as s


class Outcomes(unittest.TestCase):
    def setUp(self):
        idx = self.idx = np.array(list(np.ndindex(8, 2, 2, 8)))
        labels = s.SIGNS
        history = np.broadcast_to(
            labels[:, None, :] * np.array([1, -1])[:, None], (8, 4, 2, 2)
        ).copy()
        current = np.tile(np.array([[1, 1], [-1, -1]]), (8, 1, 1))
        self.plan = s.src.plan(history, current)
        self.choice = np.broadcast_to(1 - 2 * idx[:, 2], (2, 4, 15, 256)).copy()
        self.choice[:, :, 9, :] *= labels[:, None, 0]

    def test_odd(self):
        out = s.evaluate(self.plan, self.choice, self.idx)
        self.assertTrue(out["odd"][:, 9].all())
        self.assertFalse(out["odd"][:, 3].any())
        np.testing.assert_allclose(
            out["action"][:, :, 0, :, 9], out["action"][:, :, 1, :, 9], atol=1e-12
        )
        np.testing.assert_allclose(
            out["identity"][0, 0], [[0.86, 0.86, 0.86], [1, 1, 1]]
        )
        np.testing.assert_allclose(out["identity"][1, 1, 1, 2], 0.9**3)
        gap = s.compare(out, self.idx, np.ones(2, bool))
        np.testing.assert_allclose(
            gap["delta"], np.tile([0.14, 0, 0], (2, 1)), atol=1e-12
        )

    def test_wrong_anchor(self):
        out = s.evaluate(self.plan, self.choice, self.idx)
        np.testing.assert_allclose(out["semantic"][0, -1, 1, :, 9], 0, atol=1e-12)
        np.testing.assert_allclose(out["action"][0, -1, 1, :, 9], 1)
        np.testing.assert_allclose(out["action"][0, -1, 1, :, 3], 0, atol=1e-12)

    def test_bad_plan(self):
        with self.assertRaises(ValueError):
            s.evaluate(self.plan[:7], self.choice, self.idx)
