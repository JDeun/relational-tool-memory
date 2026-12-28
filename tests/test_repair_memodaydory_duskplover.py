import unittest

import rtm_repair_memodaydory_duskplover as s


class Routes(unittest.TestCase):
    def test_overlap(self):
        q = s.Q
        p = s.distribution(q(3, 5), q(2, 5), q(1, 2), q(1, 2), q(0), True)
        self.assertEqual(
            p, s.distribution(q(3, 5), q(2, 5), q(1), q(1, 4), q(1), False)
        )
        self.assertEqual(s.solve(s.moments(p)), ("either", (q(3, 5), q(2, 5))))
