import unittest

import rtm_repair_memodaydory_oceantern as t


class Fresh(unittest.TestCase):
    def test_response(self):
        m = t.fresh(t.ENV[0], t.Q(1, 2), t.Q(1), t.Q(0))
        self.assertEqual(m[2], (t.Q(1, 4), t.Q(3, 32)))
        self.assertEqual(t.solve(m), (*t.ENV[0], 0, t.Q(1, 2)))
