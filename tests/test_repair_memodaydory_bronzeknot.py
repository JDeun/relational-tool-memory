import unittest

import numpy as np
import rtm_repair_memodaydory_bronzeknot as r


class Transport(unittest.TestCase):
    def test_identity(self):
        self.assertTrue(
            np.array_equal(r.transport(np.arange(4), np.ones(4)), np.arange(35))
        )

    def test_axis(self):
        for perm in r.permutations(range(4)):
            p = np.array(perm)
            for sign in r.g.f.S:
                a = r.transport(p, sign)
                self.assertEqual(sorted(a), list(range(35)))
            self.assertTrue(
                np.array_equal(
                    r.request(r.request(np.arange(8), p), np.argsort(p)), np.arange(8)
                )
            )
