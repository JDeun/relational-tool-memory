import unittest

import numpy as np
import rtm_repair_memodaydory_jaspergodwit as r


class Probe(unittest.TestCase):
    def test_counterexample(self):
        self.assertEqual(r.exact(), ["1/2", "3/10", "-9/100", "121/81", "2/5", "3/10"])

    def test_censor(self):
        v = np.broadcast_to(
            np.array([0.18, 0.13, 0.69])[None, None, :, None], (3, 2, 3, 5)
        )
        y = r.select(v, np.zeros(3, int), np.array([2, 0, 1]))
        np.testing.assert_array_equal(y[:, 0], [1.0, 0.13, 0.69])
        with self.assertRaises(ValueError):
            r.select(v, np.zeros(3, int), np.array([2, 3, 1]))
