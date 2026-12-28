import unittest

import numpy as np
import rtm_repair_memodaydory_citrusswift as t


class Guard(unittest.TestCase):
    def test_strict(self):
        p = np.array(
            [[0.3, 0.2, 0.3, 0.2], [0.5, 0.1, 0.3, 0.1], [0.8, 0.1, 0.06, 0.04]]
        )
        safe = t.safe(p)
        self.assertFalse(safe[0].any())
        self.assertFalse(safe[1, 0])
        self.assertTrue(safe[2].all())
