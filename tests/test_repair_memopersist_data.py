import unittest

import numpy as np
import rtm_repair_memopersist_data as p


class Heldout(unittest.TestCase):
    def test_overlap(self):
        self.assertEqual(len(set(p.FIELDS)), 16)
        x = np.arange(576).reshape(64, 3, 3)
        p.check_fresh(x, [(1, x + 576)])
        with self.assertRaisesRegex(ValueError, "R7822"):
            p.check_fresh(x, [(1, x + 576), (7822, x + 573)])
        x[4] = x[0]
        with self.assertRaisesRegex(ValueError, "Duplicate"):
            p.check_fresh(x, [])
