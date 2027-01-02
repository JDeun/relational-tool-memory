import unittest

import numpy as np
import rtm_repair_memodaydory_moorbankswift as x


class TestIntervals(unittest.TestCase):
    def test_empty(self):
        tab = np.array([[0.2, 0.3, 0, 0], [0.3, 0.2, 0, 0]])
        pool = np.eye(8)
        self.assertIsNone(x.trim(tab, pool, 0.2, 0.5, 0.7, 0.1))
        self.assertIsNone(x.trim(tab, pool, 0.2, 0.8, 0.5, 0.2))
        self.assertEqual(x.trim(tab, pool, 0.2, 0.5, 0.25, 0.05), 1)

    def test_endpoint(self):
        seed = 253566001
        trace = x.f.collect(seed, 4, 5, x.m.train(seed, x.f.z.Clock))
        stream = x.h.encode(trace)
        theta = np.array([0.1, 0.6, 0.2, 1.5])
        quick = x.model(stream, theta, "normal")
        truth = x.h.exact(stream)
        width = x.radius([(stream, truth)], theta, "normal")
        path = x.decide(stream, quick, width)
        self.assertEqual([j[0] for j in path], [j[0] for j in truth])
        self.assertTrue(all(not s.done for _, s, *_ in trace))
        x.restore(stream, theta, width, quick, path)
