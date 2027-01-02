import unittest

import numpy as np
import rtm_repair_memodaydory_violetrail as q


class Receipts(unittest.TestCase):
    def test_marginal(self):
        rng = np.random.default_rng(82599001)
        n = q.d.train(rng)
        s = q.d.posterior(n, q.c.draw(rng, 8).history)
        i, j = q.d.random_ids(rng, 8)
        buf = q.build(n, s, i, j, 0.56)
        got = q.read(q.one(buf, 0 * i + 2), 0 * j + 2)
        np.testing.assert_allclose(got, s @ n.target, rtol=0, atol=1.0e-12)

    def test_deadline(self):
        self.assertFalse(np.array_equal(q.WEIGHTS[1], q.WEIGHTS[3]))
