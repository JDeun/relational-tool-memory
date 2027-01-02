import unittest

import rtm_repair_memodaydory_seaeagle as t


class Equal(unittest.TestCase):
    def test_known(self):
        a = t.stream((1, 1, 0), t.Q(1, 3), t.Q(1))[0]
        self.assertEqual(a, [[0, 0, 1], [0, 1, 0], [0, 0, 0]])

    def test_avoid(self):
        self.assertEqual(t.hazard([t.Q(0), t.Q(1)]), [0, 1])
        self.assertIsNone(t.stream((0, 0), t.Q(0), t.Q(1)))
