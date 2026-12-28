import unittest

import numpy as np
import rtm_repair_memodaydory_ivorywhimbrel as s


class Queries(unittest.TestCase):
    def test_dimensions(self):
        self.assertEqual(s.check(), [4, 2, 4, 0, 2])

    def test_zero(self):
        self.assertEqual(s.slots(np.zeros((3, 3))), 6)

    def test_contact(self):
        self.assertGreater(s.trial(110199001)["leak"], 0)
