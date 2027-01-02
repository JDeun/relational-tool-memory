import unittest

import numpy as np
import torch
from route_lab import make
from route_memory import Routes
from route_threshold import sparse


class TestCutoff(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(484301050)
        torch.set_num_threads(1)
        self.net = Routes()
        self.x = make(484301051, per=16).public()

    def test_all_and_none(self):
        for cutoff, rule, expected in (
            (np.inf, "one", [64]),
            (-np.inf, "three", [64] * 3),
        ):
            p, d, _, sizes = sparse(self.net, self.x, cutoff)
            self.assertEqual(expected, sizes)
            np.testing.assert_allclose(
                self.net.run(self.x, rule=rule)[0], p, atol=1e-12, rtol=0
            )
            self.assertTrue((d == len(expected)).all())

    def test_isolation(self):
        threshold = float(np.median(sparse(self.net, self.x, 0)[2]))
        p, d, _, sizes = sparse(self.net, self.x, threshold)
        self.assertEqual(sizes, [64, 32, 32])
        for i in [0, 1, 23, 42]:
            q, e, _, _ = sparse(self.net, [x[i : i + 1] for x in self.x], threshold)
            np.testing.assert_allclose(p[i], q[0], atol=1e-12, rtol=0)
            self.assertEqual(d[i], e[0])
