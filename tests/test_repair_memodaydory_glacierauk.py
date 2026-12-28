import unittest

import numpy as np
import rtm_repair_memodaydory_glacierauk as a


class Basis(unittest.TestCase):
    def test_zero(self):
        err = a.compare(0.0, np.eye(35)[:16], a.g.f.S, 0.0)
        np.testing.assert_allclose(err, 0, atol=1.0e-14)
        self.assertEqual(a.missing()[0], 4)
