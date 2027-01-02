import unittest

import rtm_repair_memodaydory_sunfalcon as f


class Fault(unittest.TestCase):
    def test_uniform(self):
        self.assertEqual(f.joint(f.Q(1), f.Q(0)), (f.Q(1, 4),) * 4)

    def test_copy(self):
        self.assertEqual(f.joint(f.Q(1), f.Q(1)), (f.Q(1, 2), 0, 0, f.Q(1, 2)))
