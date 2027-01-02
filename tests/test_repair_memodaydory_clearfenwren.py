import unittest

import numpy as np
import rtm_repair_memodaydory_clearfenwren as d


class TestPosterior(unittest.TestCase):
    def test_cartesian(self):
        q = d.payoff([(1, 2), (3, 4)], np.array([0.4, 0.6]))
        np.testing.assert_allclose(q[3, 2], [0.6, 0.4, 0])
        self.assertEqual(d.GRID.shape, (153, 3))
        self.assertTrue(np.all(d.GRID.sum(1) == 1))

    def test_policy(self):
        seed = 253766001
        counts = d.m.train(seed, d.f.z.Clock)
        traces = [d.f.collect(seed, 0, j, counts) for j in (0, 1)]
        theta = d.train(traces, False, 1)
        row, data = d.validate(seed, 1, counts, theta, theta)
        self.assertEqual(row["n"], 24)
        result = d.evaluate(*data)
        for i in range(3):
            index = np.argmax(d.GRID[:, i])
            self.assertAlmostEqual(result["upper"][index], result["headroom"][i])
