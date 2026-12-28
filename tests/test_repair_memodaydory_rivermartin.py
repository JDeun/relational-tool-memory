import unittest

import rtm_repair_memodaydory_rivermartin as m


class Horizon(unittest.TestCase):
    def test_known(self):
        for r in m.design(m.Q(3, 5), 1):
            self.assertEqual(set(r), {m.Q(27, 50)})
