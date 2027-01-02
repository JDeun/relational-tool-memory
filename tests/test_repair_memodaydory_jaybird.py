import unittest

import rtm_repair_memodaydory_jaybird as j


class Direct(unittest.TestCase):
    def test_switch(self):
        self.assertEqual(j.outcomes([0, 1, 0], 0), [0, 0, 0, 1])
        self.assertEqual(j.outcomes([0, 1, 0], 1), [1, 0, 0, 0])

    def test_mass(self):
        self.assertEqual(len(list(j.states())), 165)
