"""Synthetic held inputs with interleaved tools, swapped settings and a tie."""

import unittest

from rtm_repair_memodaydory_grid_crosscheck import check


class CrosscheckTest(unittest.TestCase):
    def setUp(self):
        self.held = [[5, 1] for _ in range(8)]
        self.pilot, self.targets = [], []
        self.d = {
            "arms": ["constant", "positive"],
            "bits": [[[True] * 8, [False] * 8] for _ in range(8)],
            "layout": [[b + 8 * j for j in range(4)] for b in range(8)],
            "flip": [1 - t % 2 for t in range(8)],
            "pick": [[t % 2, 1 - t % 2] for t in range(8)],
            "conditional": [[[0.75, 0.25], [0.5, 1.0]] for _ in range(8)],
        }
        for t in range(8):
            for h, x in enumerate(self.held[t]):
                for k in (0, 1):
                    y = bool(k if h == 0 else t % 2)
                    dest = self.pilot if k == self.d["pick"][t][h] else self.targets
                    dest.append({"t": t, "x": x, "k": k, "y": y, "raw": "synthetic"})
                    for language in (0, 1):
                        b = 4 * (t % 2) + 2 * h + language
                        j = 2 * (t // 2) + (k if t % 2 else 1 - k)
                        self.d["bits"][b][1][j] = y
        self.pilot.reverse()

    def run_check(self):
        return check(self.d, self.pilot, self.targets, self.held)

    def test_counts(self):
        self.d["bits"][1][1][2] = False
        result = self.run_check()
        self.assertEqual(result["hits"], {"constant": 32, "positive": 63})
        self.assertEqual(result["both"], {"constant": 8, "positive": 31})
        self.assertEqual(result["gains"]["constant"], 32)
        self.assertEqual(result["losses"]["constant"], 1)
        self.assertEqual(
            result["omissions"]["positive"], [55, 55, 56, 55, 55, 55, 55, 55]
        )
        self.assertEqual(
            result["recheck"], {"conditional": 16, "copy": 8, "opposite": 8}
        )

    def test_invalid_observations_and_layout(self):
        with self.assertRaises(ValueError):
            check(self.d, self.targets, self.pilot, self.held)
        self.targets[0], old = self.targets[1], self.targets[0]
        with self.assertRaises(ValueError):
            self.run_check()
        self.targets[0] = old
        self.d["layout"][0][1] = self.d["layout"][1][2]
        with self.assertRaises(ValueError):
            self.run_check()
