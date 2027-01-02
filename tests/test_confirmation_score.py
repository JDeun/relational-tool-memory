import unittest
from unittest.mock import patch

import numpy as np
import rtm_carry_online_budget_confirmation_score as s


class Score(unittest.TestCase):
    def test_family(self):
        self.assertEqual(s.CONTRASTS[-4:], ((8, 21), (8, 24), (8, 25), (18, 23)))
        x = np.broadcast_to(np.arange(26.0), (2, 4, 4, 2, 2, 2, 26))
        delta = s.differences(x)
        np.testing.assert_array_equal(
            delta[0, 0, 0, 0, 0, 0], [-j for j in range(1, 26)] + [-13, -16, -17, -5]
        )
        with self.assertRaises(ValueError):
            s.differences(x[:, :3])

    def test_verdict(self):
        a = np.full((2, 26), s.TARGET + 1e-8)
        l = np.ones((2, 2, 2, 2, 29))
        ok = l > 0
        guard = np.zeros((2, 6, 2, 2, 2, 26))

        def run():
            return s.verdict(a, l, ok, guard)["pass"]

        l[..., 25:] = -1
        self.assertTrue(run())
        ok[0, 0, 0, 0, 24] = False
        self.assertFalse(run())
        ok[:] = True
        l[0, 1, 0, 0, 3] = 0
        self.assertFalse(run())
        l[0, 1, 0, 0, 3] = 1
        guard[1, 2, 0, 1, 1, 0] = -1.1e-12
        self.assertFalse(run())
        guard[1, 2, 0, 1, 1, 0] = -1e-12
        self.assertTrue(run())
        a[1, 0] = s.TARGET
        self.assertFalse(run())

    def test_scores(self):
        y = np.zeros((256, 64), dtype=int)
        y[128:] = 1
        masks = {k: np.ones_like(y, dtype=bool) for k in s.WINDOWS}
        a = np.zeros((2, 2, 2, 256, 64, 26, 2))
        a[..., 0, 0] = 0.1
        a[..., 0, 1] = -0.02
        b = s.reduce_panel(a, y, masks)
        np.testing.assert_allclose(b[0][0, ..., 0], 0.1)
        np.testing.assert_allclose(b[0][1, ..., 0], -0.02)
        with patch.object(s, "DRAWS", 64):
            out = s.summarize([b] * 4)
        self.assertEqual(out["harm"][0][0], 20)
        self.assertFalse(out["pass"])
        self.assertEqual(out["positivePrimary"], [0, 0])
        self.assertIsNone(out["intervals"][0][0][0][0][0][1])
        y[0, 0] = 2
        with self.assertRaises(ValueError):
            s.reduce_panel(a, y, masks)
