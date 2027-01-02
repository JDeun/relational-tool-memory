"""Manual pooled projection and schedule checks. No benchmark run."""

import unittest

try:
    import numpy as np
except ModuleNotFoundError:
    np = None
else:
    import rtm_repair_memodaydory_lanyard as l


@unittest.skipIf(np is None, "requires numpy")
class Lanyard(unittest.TestCase):
    def test_pooled_residual(self):
        proj = np.array([[1.0, -1.0], [0.0, 1.0]])
        y = np.array([[[1.0, 2.0], [3.0, 4.0]]])
        r = np.array([[[1.0, 0.0], [0.0, 2.0]]])
        a = np.array([[[1.0, 0.0], [0.5, 0.5]]])
        head = np.array([1.0, 0.0, 0.0, -1.0])
        for kind in l.MODES:
            self.assertAlmostEqual(l.read(kind, proj, head, (y, r, a)).item(), 0.0)
        with self.assertRaises(ValueError):
            l.read("bad", proj, head, (y, r, a))

    def test_separate_runs(self):
        self.assertEqual(len(set(l.order())), 12)
        with self.assertRaises(ValueError):
            l.check({"runs": []})
