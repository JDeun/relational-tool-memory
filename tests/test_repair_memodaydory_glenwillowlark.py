import unittest

import numpy as np
import rtm_repair_memodaydory_glenwillowlark as x


class Update(unittest.TestCase):
    def test_order(self):
        rng = x.a.stream(270766001, 99, 5)
        m = rng.random((10, 2, 16, 3, 3, 2, 2))
        m /= m.sum()
        ev = rng.random((10, 2))
        q = m * ev[:, None, None, None, None, None, :]
        np.testing.assert_allclose(
            x.posterior(x.j.marginal(m), ev),
            x.j.marginal(q / q.sum()),
            atol=1e-14,
            rtol=1e-13,
        )

    def test_real(self):
        seed = 270766001
        params, prev, applied, raw = x.teach(seed)
        self.assertEqual(len(raw), 384)
        np.testing.assert_array_equal(applied[2], prev[2])
        init = x.b.narrow(x.u.start(seed))
        weights = [
            x.u.fit(inp, init, flag, x.b.shared)
            for inp, flag in ((applied, True), (applied, False), (prev, True))
        ]
        row = x.trial(seed, 0, "switch", params, weights)
        self.assertEqual(row["scores"]["direct"], row["scores"]["memory"])
        self.assertIn("before", row["scores"])
