import unittest

import rtm_repair_memodaydory_mauvediver as s


class Exact(unittest.TestCase):
    def test_switch(self):
        self.assertEqual(s.compare(s.Q(9, 16))[5], "1/2")
        self.assertIsNone(s.compare(s.Q(3, 4))[5])

    def test_cancel(self):
        # No reply is informative only if the response probability depends on cause.
        for local in (True, False):
            self.assertEqual(
                s.one(local, s.Q(3, 4), s.Q(0)), (s.Q(1, 2), s.Q(3, 4), 0.0)
            )
        s.trial(102999001)
