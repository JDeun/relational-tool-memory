import unittest

from rtm_csv_check import bits, exact, grading, required, values


class BoundTest(unittest.TestCase):
    def test_upper(self):
        h = required((0, 3, 1, 1, 0))
        self.assertEqual([exact(i, h) for i in range(5)], [4, 4, 8, 16, 16])

    def test_observed(self):
        p = {"probes": [0], "choices": [[1, 0], [0, 0]], "expected": 0.5}
        x = (0, 0, 1, 0)
        r = [[[0, 0]], [1, 0], values([1, 0])]
        target = bits((0, 2, 1, 1, 0), x)
        self.assertEqual(grading(p, r, x, target)["both"], 0)
        r[0][0][1] = 1
        with self.assertRaises(AssertionError):
            grading(p, r, x, target)
