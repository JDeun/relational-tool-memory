import unittest

import rtm_repair_memodaydory_mattekite as a


class Inverse(unittest.TestCase):
    def test_basis(self):
        basis = [[int(i == j) for j in a.A] for i in a.A]
        self.assertEqual(
            a.transform(a.transform(basis)), [[16 * x for x in row] for row in basis]
        )

    def test_mechanism(self):
        self.assertEqual(a.audit(3), list(a.PI))
