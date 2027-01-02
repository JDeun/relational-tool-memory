import unittest

import rtm_repair_memodaydory_cutlassfish as f


class Counts(unittest.TestCase):
    def test_shift(self):
        d = (11, -5, 1, 9, -2)
        exponents = tuple(20 + f.dot(d, h) for h in f.FEATURES)
        self.assertEqual(f.coefficients(exponents), d)

    def test_signs(self):
        self.assertEqual(f.gram(((1, 1), (-1, 1))), ((2, 0), (0, 2)))

    def test_cancelling_receipts(self):
        log = ((1, 0), (3, 1), (4, 0)) * 4
        self.assertEqual(f.replay(log), f.replay(log + ((1, 1), (1, 0))))
        self.assertEqual(f.replay(log), f.state(f.differences(log)))

    def test_static_count(self):
        self.assertEqual(f.multiplicity(17, (9, 0, 0, 0, 0)), 70)
        self.assertEqual(f.multiplicity(18, (9, 0, 0, 0, 0)), 0)

    def test_decision_tie(self):
        self.assertEqual(f.answers((2,) * 8), (0, 0, 0, 0, 0))

    def test_manual_add(self):
        d = (8, 7, -6, 5, 4)
        self.assertEqual(f.append(d, (2, 0)), (8, 7, -7, 5, 4))
