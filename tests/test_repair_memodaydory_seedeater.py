import unittest

import rtm_repair_memodaydory_seedeater as s


class Linear(unittest.TestCase):
    def test_symmetry(self):
        self.assertEqual(s.walsh([1, 2, 3, 4], 1), -2)
        self.assertEqual(s.walsh([1, 2, 3, 4], 0), 10)

    def test_delta(self):
        law = [1] + [0] * 7
        self.assertEqual(
            s.posterior(law, [1] * 8, list(range(-4, 4))), (False,) * 5 + (True,) * 3
        )
