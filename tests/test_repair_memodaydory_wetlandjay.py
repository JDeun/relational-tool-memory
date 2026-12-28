import unittest

import numpy as np
import rtm_repair_memodaydory_wetlandjay as w


class Lookahead(unittest.TestCase):
    def test_gain(self):
        t = w.t
        rows = t.generate(np.random.default_rng(812017), t.LAWS[3], 2, 5)
        s = t.observe(t.start((2, 12), w.ARM), w.ARM, rows[0, 0])
        first, both = w.gains(s, True)
        self.assertTrue(np.allclose(first[:, :, 0], t.values(s, w.ARM)))
        self.assertTrue((both >= first - 1.0e-12).all())
        ref = w.forecast(rows, 0)
        self.assertTrue(np.array_equal(ref[2], t.run(rows, w.ARM)[0]))
        for mode in range(7):
            self.assertTrue(np.array_equal(ref[1], w.forecast(rows, mode, ref[-1])[1]))
