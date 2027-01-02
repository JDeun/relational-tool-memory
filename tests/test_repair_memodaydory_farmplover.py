import unittest

import rtm_repair_memodaydory_farmplover as r


class Uninformative(unittest.TestCase):
    def test_reset(self):
        for k in range(1, 5):
            self.assertEqual(
                r.likelihood([1, 1, 2], [1, -1, -1], k, r.Q(1), r.Q(0)), r.Q(1, 8)
            )
