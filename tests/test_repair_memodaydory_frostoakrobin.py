import unittest

import numpy as np
import rtm_repair_memodaydory_frostoakrobin as d


class Moments(unittest.TestCase):
    def test_direct(self):
        rng = np.random.default_rng(262766001)
        for n in range(1, 23):
            state = rng.dirichlet(np.ones(36)).reshape(3, 3, 2, 2)
            signs = rng.integers(2, size=n).tolist()
            ev = rng.random(2)
            r, q, c = d.two(state, ev, signs)
            first = d.u.step(state, ev, signs)
            np.testing.assert_allclose(d.u.mode(first), r)
            for j in (0, 1):
                for m in (0, 1):
                    second = d.u.step(first, np.eye(2)[m], [*signs, j])
                    self.assertAlmostEqual(q[j, m], r[m] * d.u.mode(second)[1])
            np.testing.assert_allclose(c.sum(1), q.sum(1))

    def test_equal(self):
        r, q, c = d.two(d.u.start(), np.ones(2), [0])
        self.assertAlmostEqual(r[0], 0.5)
        self.assertGreater(np.max(abs(q - c)), 0.001)
