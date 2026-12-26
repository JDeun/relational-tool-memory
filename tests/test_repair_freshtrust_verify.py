import unittest

import numpy as np
from rtm_repair_freshtrust_verify import compare


class Signed(unittest.TestCase):
    def test_tiny_sign_error(self):
        e = np.zeros((1, 1))
        x = np.full((1,), 3e-12)
        fixed = {k: e.copy() for k in ("choice", "damaged", "extra", "restore")}
        fixed["signal"] = x
        result = (e[0], e[0], e, e, e[0], e[0], x)
        self.assertEqual(compare(fixed, 0, result)[2], 0.0)
        with self.assertRaises(ValueError):
            compare(fixed, 0, (*result[:-1], -x))
