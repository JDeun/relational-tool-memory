import unittest

import numpy as np
import rtm_repair_memodaydory_sageavocet as m


class Reset(unittest.TestCase):
    def test_anchor(self):
        rng = np.random.default_rng(97599001)
        p = rng.dirichlet(np.ones(81))
        anchor = m.reset(p)
        self.assertAlmostEqual(anchor.sum(), 1)
        rows = rng.uniform(0.01, 0.02, (96, 81))
        q = m.update(p, rows[:50], anchor)
        np.testing.assert_array_equal(
            m.update(q, rows[50:], anchor), m.update(p, rows, anchor)
        )
        np.testing.assert_allclose(
            m.update(p, rows, m.b.s.a.PRIOR), m.o.advance(p, rows)
        )

    def test_order(self):
        self.assertEqual(m.PATHS[2][:4], m.PATHS[3][:4])
