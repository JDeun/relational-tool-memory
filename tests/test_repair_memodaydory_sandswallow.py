import unittest

import numpy as np
import rtm_repair_memodaydory_sandswallow as r


class Reset(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(98999001)
        self.w, self.a = rng.dirichlet(np.ones(81), 2)
        self.y = rng.uniform(0.01, 0.95, (16, 81))

    def test_prefix(self):
        w, a, y = self.w, self.a, self.y
        p = r.pooled(w, y, a)
        for i in range(16):
            changed = y.copy()
            changed[i:] = 1 - y[i:]
            np.testing.assert_array_equal(p[: i + 1], r.pooled(w, changed, a)[: i + 1])
        exact, last = r.t.stream.filter_rows(0.75 * w + 0.25 * a, a, y, 0)
        np.testing.assert_allclose(p, np.vstack((exact, last)), rtol=0, atol=1e-14)

    def test_revision(self):
        w, a, y = self.w, self.a, self.y
        ref = r.settle("group", w, y, a)
        old = y[4].copy()
        for update in (1 - old, np.ones_like(old), old, old):
            y[4] = update
            p = r.settle("group", w, y, a)
            oracle = r.t.stream.amend(0.75 * w + 0.25 * a, a, y, [(4, update)], 0)
            np.testing.assert_allclose(p, oracle, atol=1e-14, rtol=0)
        np.testing.assert_array_equal(ref, p)
