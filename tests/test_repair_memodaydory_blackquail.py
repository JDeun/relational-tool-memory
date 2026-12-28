import unittest

import rtm_repair_memodaydory_blackquail as q


class Intervene(unittest.TestCase):
    def test_independent(self):
        self.assertEqual(q.match(q.h.A, 0), q.Q(25, 32))

    def test_prior(self):
        self.assertEqual(q.integrate(1, 0)[0], q.Q(1, 2))
