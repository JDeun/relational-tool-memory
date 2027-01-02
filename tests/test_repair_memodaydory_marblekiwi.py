import unittest

import numpy as np
import rtm_repair_memodaydory_marblekiwi as r


class Check(unittest.TestCase):
    def test_row(self):
        self.assertLess(max(r.trial(101999001)["errors"]), 1.0e-10)

    def test_all(self):
        bits = r.gen.f.S
        for p in np.eye(22):
            w = np.tile(p, (16, 1))
            tab = r.read(r.features(w, 0.89), bits)
            np.testing.assert_allclose(
                tab, r.fit.t.tables(r.gen.f.kernel(0.89), w @ r.gen.P, bits)
            )
        with self.assertRaises(ValueError):
            r.read(np.zeros((16, 4, 2)), bits)
