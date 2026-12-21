import unittest

import numpy as np
import rtm_repair_livepair_policy as p


class LiveSurvey(unittest.TestCase):
    def test_limits(self):
        value, act, h = p.solve(0.5)
        np.testing.assert_array_equal(act, -1)
        np.testing.assert_allclose(value[:, -1], 0.25)
        self.assertAlmostEqual(h[-1], 0)
        with self.assertRaises(ValueError):
            p.solve(-0.1)

    def test_no_reuse_or_leak(self):
        obs = p.past.NODES[(p.past.NODES != 2).all(1)]
        h, stop = p.past.trust.freeze(obs)
        prev = p.past.trace(obs, {"h": h, "stop": stop})
        out = p.paths(prev)
        sequences = out["sequence"]
        c = np.r_[p.COSTS, 0][sequences].sum(-1)
        self.assertLessEqual(c.max(), 8)
        for seq, belief in zip(sequences, out["h"], strict=True):
            prefixes = {}
            for order, row, mean in zip(seq, p.OBS, belief, strict=True):
                path = ()
                for j in order:
                    if j < 0:
                        break
                    self.assertEqual(prefixes.setdefault(path, j), j)
                    self.assertNotIn(j, [i for i, _ in path])
                    path += ((j, row[j]),)
                self.assertEqual(prefixes.setdefault(path, (-1, mean)), (-1, mean))

    def test_probabilities(self):
        np.testing.assert_allclose(p.prior().sum(1), 0.5)
        np.testing.assert_allclose(p.prior()[0, ::-1], p.prior()[1])
        value, act, _ = p.solve()
        self.assertTrue((value[0] <= value[1:] + 1e-12).all())
        self.assertFalse((act[1] >= 4).any())
        self.assertTrue(((act[2] >= 4) | (act[2] < 0)).all())
