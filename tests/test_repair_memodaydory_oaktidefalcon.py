import unittest

import numpy as np
import rtm_repair_memodaydory_oaktidefalcon as e


class TestOrder(unittest.TestCase):
    def test_counts(self):
        job = e.Snapshot(164956001, 48, 6, 0.1, 1)
        z = job.observe()
        self.assertEqual(z.shape, (16, 96))
        self.assertEqual(job.history.calls, z.size)
        np.testing.assert_allclose(job._law, 0.55)
        np.testing.assert_array_equal(
            np.sort(job._order, axis=1), np.tile(np.arange(6), (96, 1))
        )

    def test_all(self):
        model = e.b.fit(164956002)
        for k in e.a.CASES:
            self.assertLess(e.trial(164956100 + k, k, model, 96)["error"], 2e-12)

    def test_hard(self):
        self.assertTrue((e.retention(np.array([0, 1])) < 1).all())
