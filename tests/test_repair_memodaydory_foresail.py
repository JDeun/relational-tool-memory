import unittest

import rtm_repair_memodaydory_foresail as f


class ForesailTest(unittest.TestCase):
    def test_true_input(self):
        self.assertEqual(f.input_law(0, 1, 1), [(9, 3, 3, 1), (0, 4, 12, 0)])

    def test_swap(self):
        h = ("10/01", "10/00", "11/01", "10")
        self.assertEqual(f.swap(h)[1], "00/00")
        self.assertEqual(f.swap(f.swap(h)), h)

    def test_hit(self):
        y = [[4, 1, 2, 3], [4, 1, 0, 0], [0, 0, 2, 3]]
        self.assertEqual(f.actual(y, (1, [0, 3])), (17, 7, 10, 238))
        self.assertEqual(f.choose(y), (1, [0, 3]))

    def test_noisy_probe(self):
        z = f.branches((1, 0, 0, 0), (0,), "0", 1)
        y = f.outputs((0,), z, f.input_law(0, 1, 1))
        self.assertEqual(y[0], [80, 48])
        self.assertEqual(y[1], y[0])
        self.assertEqual(y[2], [0, 0])
        self.assertEqual(y[3], [60, 36])
