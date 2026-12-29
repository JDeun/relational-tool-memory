import unittest

import numpy as np
import rtm_repair_memodaydory_mistmeadowdove as d


class TestPrior(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.p, cls.w, cls.plan, cls.R, cls.trace = d.train(151746001, n=1536)

    def test_monotone(self):
        np.testing.assert_array_equal(self.R, self.R.T)
        self.assertTrue(np.all(np.diff(self.trace) >= -1.0e-9))
        self.assertTrue(self.R.min() > 0)
        self.assertAlmostEqual(self.R.sum(), 1)

    def test_flip(self):
        q = d.data(151746002, self.plan, 512)
        a, _ = d.estimate(q)
        b, _ = d.estimate(q[:, ::-1])
        np.testing.assert_allclose(a, b, atol=1.0e-14, rtol=0)

    def test_agnostic(self):
        q, _ = d.estimate(np.ones((15, 2, 3)))
        np.testing.assert_allclose(q, 1 / 9)

    def test_outer(self):
        q = np.random.default_rng(151746003).random((512, 2, 6))
        x, y, z = d.normalize(q, d.remove_link(self.R))
        np.testing.assert_allclose(z, x * y)

    def test_old(self):
        q = np.random.default_rng(151746004).random((512, 2, 6))
        np.testing.assert_allclose(d.normalize(q, d.OLD), d.b.normalized(q))

    def test_no_mass_leak(self):
        t = d.b.Tool(np.random.default_rng(151746005), (192, 2), d.CASES[-1], 6)
        _, idx = d.b.prefix(t, self.plan)
        t.truth.clear()
        t._c.clear()
        t.groups.clear()
        t._noise.clear()
        q = d.policies(t, self.plan, idx, self.p, self.R)
        self.assertEqual(q["memory"].shape, (192,))

    def test_controls(self):
        t = d.trial(151746006, d.CASES[4], self.p, self.w, self.plan, self.R, n=512)
        self.assertEqual(t["scores"]["direct"]["hits"], t["scores"]["memory"]["hits"])
