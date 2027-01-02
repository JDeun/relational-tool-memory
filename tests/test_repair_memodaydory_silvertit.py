import unittest

import rtm_repair_memodaydory_silvertit as t


class Sequential(unittest.TestCase):
    def test_factor(self):
        self.assertEqual(t.trajectory((1,))[0][0], t.Q(7, 5))
        for seq in ((0, 1), (-1, 0, 1, 1)):
            row = t.trajectory(seq)[-1]
            mean = [
                sum(
                    t.step(row, len(seq) + 1, f)[j] * w
                    for f, w in zip(t.FACTOR, (1, 2, 1), strict=True)
                )
                / 4
                for j in range(2)
            ]
            self.assertEqual(tuple(mean), row[:2])
