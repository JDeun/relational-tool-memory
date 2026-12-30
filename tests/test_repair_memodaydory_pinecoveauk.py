import unittest

import numpy as np
import rtm_repair_memodaydory_pinecoveauk as f


class TestMargins(unittest.TestCase):
    def test_stable(self):
        x = np.array([0.01, 0.04, 0.95])
        self.assertTrue(f.certificate(x, x[::-1] * 0.05 + x * 0.95)["stable"])
        self.assertTrue(f.certificate(x, x[::-1])["changed"])
        self.assertEqual(f.rank(np.array([0.5 - 4e-13, 0.5 + 4e-13])), 0)

    def test_trace(self):
        seed = 253166001
        traces = f.collect(seed, 4, 2, f.m.train(seed, f.z.Clock))
        calls = [s.calls for _, s, *_ in traces]
        self.assertTrue(all(list(c) == ["same"] and len(c["same"]) == 2 for c in calls))
        self.assertTrue(
            all(np.all(row[5].sum(1) == 1) and len(row[4]) >= 2 for row in traces)
        )
        self.assertEqual(tuple(f.labels([traces]).shape), (24, 1, 8))
