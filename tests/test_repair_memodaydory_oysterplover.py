import unittest

import numpy as np
import rtm_repair_memodaydory_oysterplover as o


class Markov(unittest.TestCase):
    def test_shared(self):
        w = o.h.draw(np.random.default_rng(991380), 32, 5)
        x = o.observe(w)
        p = o.a.params()
        old = o.a.forward(p, x)[0]
        new = o.forward(x, p, 3, 0)[0]
        np.testing.assert_allclose(old, new)
        np.testing.assert_allclose(
            o.a.read(p, old, w.task)[0], o.read(new, p, w.task)[0]
        )
        _, beliefs, weights = o.compare(x, p, w.task)
        np.testing.assert_allclose(weights.sum(1), 1.0)
        for z in beliefs.values():
            np.testing.assert_allclose(z.sum(1), 1.0)

    def test_branches(self):
        e, c = o.effects([2 / 3, 0.5])
        self.assertAlmostEqual(e[3, 1], -1 / 8)
        self.assertEqual(c[3, 1], -1)

    def test_forget(self):
        rng = np.random.default_rng(991381)
        p = o.a.params()
        x = o.observe(o.h.draw(rng, 24, 7))
        s = o.forward(x, p, 4, 1.0)[0]
        np.testing.assert_allclose(s.sum(2), 0.25)
