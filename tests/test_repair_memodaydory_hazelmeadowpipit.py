import unittest

import numpy as np
import rtm_repair_memodaydory_hazelmeadowpipit as m


class Plan(unittest.TestCase):
    def test_gate(self):
        x = np.array([0.7, 0.702])
        self.assertIsNone(m.gate(x, x[::-1]))
        y = np.array([0.7, 0.71])
        self.assertEqual(m.gate(y, y[::-1])[:2], (1, 0))

    def test_cross(self):
        rng = np.random.default_rng(263166001)
        state = rng.dirichlet(np.ones(36)).reshape(3, 3, 2, 2)
        tabs = rng.random((3, 2, 2, 4))
        tables = (None, None, rng.random((2, 7, 2, 8)), rng.random((2, 7, 2, 8)))
        for n in range(21):
            args = state, rng.integers(2, size=n).tolist(), (tables,), tabs, (1, 0, 1)
            np.testing.assert_allclose(
                m.next_scores(*args, True),
                m.next_scores(*args, False),
                atol=1e-12,
                rtol=0,
            )
