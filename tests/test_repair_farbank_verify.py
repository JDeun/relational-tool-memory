import unittest

import numpy as np
import rtm_repair_farbank_verify as s


class CheckExtra(unittest.TestCase):
    def test_difference(self):
        items = np.arange(8).reshape(4, 2)
        fixed = {
            k: x[None]
            for k, x in zip(
                ("choice", "damaged", "extra", "restore"), items, strict=True
            )
        }
        recovered = (*items[:2], 0.01, 0.02, *items[2:])
        self.assertEqual(s.validate(fixed, 0, recovered), (0.01, 0.02))
        for k, value in fixed.items():
            with self.subTest(k=k), self.assertRaises(ValueError):
                s.validate({**fixed, k: -value}, 0, recovered)
