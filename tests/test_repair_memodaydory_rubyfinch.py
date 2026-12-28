import unittest

import rtm_repair_memodaydory_rubyfinch as r


class Cost(unittest.TestCase):
    def test_stop(self):
        self.assertEqual(r.decide(r.a.INIT, 4, r.Q(1))[0], "stop")
        self.assertEqual(r.decide(r.a.INIT, 0, r.Q(0))[1], (3, 0, 0, 0))

    def test_known(self):
        self.assertEqual(
            r.decide((1, 1, 0, 0, 0, 0), 2, r.Q(0)), ("stop", (2, 0, 2, 2))
        )
