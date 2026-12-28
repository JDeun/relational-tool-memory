import unittest

import rtm_repair_memodaydory_clayplover as m


class Lost(unittest.TestCase):
    def test_states(self):
        self.assertEqual(m.study(), [4, 8, 8, 16384])
