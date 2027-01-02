import unittest

import numpy as np
import rtm_repair_memofollowprobe_policy as p


class Budget(unittest.TestCase):
    def test_no_second_original(self):
        values = np.ones((8192, 5), int)

        def bad(a, b, c, d, e, f, get):
            q = np.full((2, 8192, 2, 23), 4)
            get(q)
            get(q)

        with self.assertRaises(ValueError):
            p.act(values, values, values, values, values[:, :2], values, values, bad)

    def test_report_not_an_exact_check(self):
        values = np.ones((8192, 5), int)
        with self.assertRaises(ValueError):
            p.act(
                values,
                values,
                values,
                values,
                values[:, :2],
                values,
                values,
                lambda *a: a[-1](np.full((2, 8192, 2, 23), 3)),
            )
