import unittest

import numpy as np
import rtm_repair_memodaydory_cloverdunlin as e


class TestTransfer(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.p = e.d.Params()
        cls.plan = e.build(cls.p)
        cls.dense = e.build(cls.p, True)

    def test_moments(self):
        x = np.arange(7**6)
        a = e.moments(self.plan, x)
        b = e.moments(self.dense, x, True)
        np.testing.assert_allclose(a, b, atol=1.0e-13, rtol=0)
        np.testing.assert_allclose(a[:, :3].sum(1), 1)

    def test_independence(self):
        x = e.moments(self.plan, np.array([[10, 400], [52, 40]]))
        a, b, s = [e.read(x, k) for k in ("memory", "local", "soft")]
        self.assertTrue(np.all((a - s) * (b - s) <= 1.0e-16))

    def test_symmetry(self):
        v = e.moments(self.plan, np.array([[10, 400], [52, 40]]))
        np.testing.assert_allclose(
            e.read(v, "soft")[:, ::-1], e.read(v[:, ::-1], "soft")
        )

    def test_reference(self):
        ref = e.c.compile_bank(self.p)
        for a, b in zip(self.plan.gain, ref.gain):
            np.testing.assert_allclose(a, b, rtol=0, atol=1.0e-13)
        x = e.trial(
            150946001,
            e.d.CASES2[0],
            self.p,
            self.dense,
            self.plan,
            ref,
            e.d.table(self.p),
            128,
        )
        self.assertEqual(x["scores"]["dense"]["hits"], x["scores"]["external"]["hits"])

    def test_cost(self):
        self.assertEqual(len(set(e.schedule())), 30)
        for k in e.ARMS:
            t = e.Tool(np.random.default_rng(150946002), (128, 2), self.p, 6)
            out = e.serve(t, self.dense if k == "dense" else self.plan, k)
            self.assertEqual(len(out[0]), 6)
