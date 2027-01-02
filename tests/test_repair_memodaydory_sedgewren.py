import unittest

import rtm_repair_memodaydory_sedgewren as t


class Exact(unittest.TestCase):
    def test_tie(self):
        for n in range(1, 14, 2):
            self.assertEqual(t.error(n, t.Q(3, 4)), t.error(n + 1, t.Q(3, 4)))
