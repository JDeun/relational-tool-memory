import unittest

import numpy as np
import rtm_repair_memodaydory_stonechatfinch as a


class Pair(unittest.TestCase):
    def test_margin(self):
        rng = np.random.default_rng(120399001)
        p = rng.uniform(0.00001, 0.99999, (256, 4))
        for c in (-1.0, 0.0, 1.0):
            v = a.adjust(p, (1, 3, c), 1)
            np.testing.assert_allclose(v @ a.BITS, p)
            np.testing.assert_allclose(v.sum(1), 1)
            self.assertGreater(v.min(), 0)
        v = rng.normal(size=(240, 4))
        m = a.fit_errors(v, np.sign(v))
        self.assertEqual(
            m["valid"][[0, 0.25, 0.5, 1].index(m["scale"])], min(m["valid"])
        )
