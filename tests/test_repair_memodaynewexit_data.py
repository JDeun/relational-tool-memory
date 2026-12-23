import unittest

import numpy as np
import rtm_repair_memodaynewexit_data as data


class Unseen(unittest.TestCase):
    def setUp(self):
        self.rows = np.array(
            [
                [[f"{j}-{k}" for k in range(9)] for j in (2 * i, 2 * i + 1)]
                for i in range(32)
            ]
        )

    def test_no_leakage_or_repetition(self):
        frozen = data.panel(self.rows, [])
        self.assertEqual(set(frozen), {"questions", "reports"})
        truth, wording = data.layout()
        for i, col in enumerate(frozen["reports"]):
            self.assertEqual(set(truth[i] @ [2, 1]), set(range(4)))
            for j, report in enumerate(col):
                for b, name in enumerate(report):
                    entry = int(name.split("-")[-1])
                    self.assertEqual(entry % 2, truth[i, j, b])
                    self.assertEqual(((entry - 1) // 2) % 2, b)
                    self.assertEqual((entry - 1) // 4, wording[i, j, b])
        with self.assertRaises(ValueError):
            data.panel(self.rows, [frozen])
        self.rows[1] = self.rows[0]
        with self.assertRaises(ValueError):
            data.panel(self.rows, [])
