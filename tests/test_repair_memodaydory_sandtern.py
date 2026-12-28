import unittest

import numpy as np
import rtm_repair_memodaydory_sandtern as f


class Early(unittest.TestCase):
    def test_cut(self):
        rng = np.random.default_rng(85799001)
        n = f.p.train(rng)
        r = f.p.h.maps(n).reshape(3, 12)
        bank = f.reference(rng, 0)
        t = f.f.make(f.p.hypotheses(n), f.f.design(rng, n, 6))[0]
        for method in ("decision", "cycle", "info"):
            choices = f.choose(f.path(t, r, bank, method))
            for key, (b, w, g) in choices.items():
                future = bank.copy()
                future[b:] = ~future[b:]
                m = f.choose(f.path(t, r, future, method))[key]
                np.testing.assert_array_equal(m[1], w)
                self.assertGreaterEqual(g, -1e-12)

    def test_utility(self):
        table = np.ones((3, 4))
        w = np.array([0.5, 0.25, 0.25])
        r = np.full((3, 12), 0.5)
        self.assertEqual(f.f.best(table, w, r), 0)
