import unittest

import numpy as np
import rtm_carry_online_budget_confirmation_source_order_symmetry as m


class TestSymmetry(unittest.TestCase):
    def test_orbits(self):
        index = m.orbit(m.CAT)
        self.assertEqual(len(np.unique(np.sort(index, axis=1), axis=0)), 8)
        np.testing.assert_array_equal(index[:, 0], np.arange(64))
        table = np.random.default_rng(1).random((2, 3, 64))
        avg = m.pool(table, index)
        np.testing.assert_array_equal(m.pool(avg, index), avg)
        np.testing.assert_allclose(avg.mean(-1), table.mean(-1))

    def test_oracle_and_skip(self):
        for rate in m.RATES:
            p = m.frozen.controls.filtering(m.CAT, rate)
            q = np.zeros((2, 3, 9, 64))
            q[:, :, -1] = p
            metrics, *_ = m.evaluate(q, rate)
            np.testing.assert_allclose(metrics[:, :, :8, 0], 0.25)
            np.testing.assert_allclose(metrics[:, :, -1, 3], 0, atol=1e-14)
            self.assertTrue((metrics[:, :, -1, 0] < 0.25).all())

    def test_gate_requires_both(self):
        a = np.zeros((3, 2, 3, 9, 5))
        a[..., 0, 0] = 0.003
        b = a[:, None].copy()
        b[2, 0, 0, 0, 1, 0] = 0.01
        g = m.gates(a, b)
        self.assertFalse(g[0, 0, 0])
        self.assertTrue(g[0, 1, 0])
        self.assertFalse(g[..., 1:].any())

    def test_decide_after_pool(self):
        q = np.zeros((2, 3, 64))
        q[..., :24] = 1
        idx = m.orbit(m.CAT)
        self.assertTrue(m.use(m.pool(q, idx)).all())
        self.assertTrue((m.pool(m.use(q), idx) < 0.5).all())
        with self.assertRaises(ValueError):
            m.use(np.array([-1.0]))
