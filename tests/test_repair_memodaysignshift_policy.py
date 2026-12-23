import unittest

import numpy as np
import rtm_repair_memodaysignshift_fit as fit
import rtm_repair_memodaysignshift_policy as policy


class SignedTest(unittest.TestCase):
    def test_only_co_conflicts(self):
        probes = np.tile([0, 1], (5, 1))
        d = np.ones((5, 8), int)
        d[0, 1] = 0
        y = np.zeros_like(probes)
        y[1, 1] = 1
        total, count = fit.evidence(d, probes, y)
        self.assertEqual(total[0, 1], 2)
        self.assertEqual(count[0, 1], 4)
        self.assertEqual(count.sum(), 8)

    def test_own_versus_others(self):
        x = np.eye(8)
        x[2, 1] = -1
        x[3, 0] = 1
        y = np.array([[[1, 0]], [[0, 1]]])
        d = np.ones((1, 8), int)
        pred = policy.decide(x[None], d, np.array([[0, 1]]), y)
        np.testing.assert_array_equal(pred[0, :, 0, :4], [[1, 0, 1, 1], [0, 1, 0, 0]])

    def test_ignore_bad_probe(self):
        y = np.array([[[1, 0]], [[0, 1]]])
        d = np.zeros((1, 8), int)
        d[:, 2:] = 1
        with self.assertRaises(ValueError):
            policy.decide(np.eye(8)[None], d, np.array([[0, 1]]), y)

    def test_symmetric_reversal(self):
        g = fit.direct.graphs()
        moves = fit.direct.transition(g)
        item = 13
        count = 30 * (1 - np.eye(8, dtype=int))
        switched = g[moves[item, 5]]
        mat, p = fit.adapt(g, moves, item, 0.6, (count * switched, count))
        self.assertGreater(p[6], 0.999)
        np.testing.assert_allclose(mat, switched, atol=1e-5)
