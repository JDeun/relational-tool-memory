import unittest

import numpy as np
import rtm_hop_score as s


class Counts(unittest.TestCase):
    def test_pair(self):
        y = np.array([[0, 1], [1, 0], [2, 1]])
        a = np.array([[1, 1], [1, 0], [2, 0]])
        b = np.array([[0, 0], [2, 0], [0, 0]])
        left, right = s.hits(a, y), s.hits(b, y)
        self.assertEqual(s.totals(left), {"first": 2, "second": 2, "both": 1})
        self.assertEqual(
            s.difference(left, right)["both"],
            {"gap": 1, "gain": 1, "loss": 0, "leave_min": 0},
        )

    def test_guard(self):
        y = np.array([[0, 1]])
        n = np.array([[2, 3]])
        c = {m: {k: [0, 0] for k in s.NAMES} for m in s.SCOPES}
        c["reordered"]["first"] = [1, 2]
        s.checked(c, y, n)
        c["hidden"]["inside"] = [2, 1]
        with self.assertRaises(ValueError):
            s.checked(c, y, n)
        del c["hidden"]["inside"]
        with self.assertRaises(ValueError):
            s.checked(c, y, n)
