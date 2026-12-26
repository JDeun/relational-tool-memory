import unittest

import numpy as np
import rtm_carry_online_budget_confirmation_source_ci_score as m


class TestCIReplay(unittest.TestCase):
    def test_validation_selection_pinned(self):
        from unittest.mock import patch

        self.assertEqual(m.locked_validation()["selected"], "frequency")
        with patch.object(m, "VALIDATION", None), self.assertRaises(ValueError):
            m.locked_validation()

    def test_archived_predictors(self):
        m.source.prev.verify(m.fit.DEST, m.FITTED)
        for i, name in enumerate(m.BONES):
            m.source.prev.verify(m.path(5729 + i, "live-" + name), m.TRAINED[i])

    def test_holdout_selection(self):
        pts = np.zeros((2, 3, len(m.ARMS), 6))
        pts[:, :, m.ARMS.index("linear"), 0] = -0.1
        self.assertEqual(m.select(pts), "linear")
        d = np.full((2, 3, len(m.ARMS) - 1), 0.01)
        ci = np.stack([d * 0.9, d * 1.1], -1)
        self.assertFalse(m.gates(d, ci, "linear", False).any())
        self.assertTrue(m.gates(d, ci, "linear", True).all())
        ci[0, 1, m.ARMS.index("linear") - 1, 0] = 0
        np.testing.assert_array_equal(
            m.gates(d, ci, "linear", True)[0, 1], [True, False]
        )

    def test_paired_restoration(self):
        p = np.full((14, 2, 3, len(m.ARMS), 3), 1 / 3.0)
        y = np.arange(14) % 3
        start = 3600 * np.arange(14)
        choice, v = m.metrics(p, y, start, y == 0, "kernel")
        self.assertEqual(choice, "kernel")
        self.assertFalse(v["passed"].any())
        np.testing.assert_array_equal(v["difference"], 0)
        p[0, 0, 0, 8] = [0, 0.6, 0.4]
        with self.assertRaises(AssertionError):
            m.metrics(p, y, start, y == 0)

    def test_excludes_outcomes(self):
        from io import BytesIO

        x = np.ones((10, 2, 8), float)
        buf = BytesIO(m.pack(x))
        np.testing.assert_array_equal(np.load(buf, allow_pickle=False), x)
        self.assertEqual(buf.read(), b"")
