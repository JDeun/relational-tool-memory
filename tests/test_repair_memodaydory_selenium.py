import unittest

import rtm_repair_memodaydory_selenium as s


class Selenium(unittest.TestCase):
    def test_prior(self):
        self.assertEqual(s.prior(s.Q(15, 16), s.Q(1)), (0, 8, 0, 120))

    def test_transitions(self):
        a = (3, 1, 2, 1)
        self.assertEqual(list(s.children(a, 1)), [(3, 1, 3, 1), (3, 1, 3, 2)])

    def test_mass(self):
        a = (1, 1, 0, 0)
        for k in (0, 1):
            l, r = s.children(a, k)
            self.assertEqual(
                s.likelihood(a),
                tuple(
                    x + y for x, y in zip(s.likelihood(l), s.likelihood(r), strict=True)
                ),
            )

    def test_sign(self):
        self.assertEqual(s.ROWS[0][1], 83)
        self.assertEqual(s.ROWS[1][2], 56)
