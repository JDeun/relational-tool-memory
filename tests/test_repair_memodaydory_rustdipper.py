import unittest

import numpy as np
import rtm_repair_memodaydory_rustdipper as d


class Factors(unittest.TestCase):
    def test_oracle(self):
        self.assertEqual(
            d.oracle(),
            [
                ["13/16", "28/39", "2/39", "2/39", "7/39"],
                ["11/16", "14/33", "4/33", "1/33", "14/33"],
            ],
        )

    def test_edges(self):
        p = np.full(35, 1 / 35)
        a = np.random.default_rng(110399001).uniform(0.8, 1.2, (18, 35))
        for h, r, k in [(0, 0.5, 0), (0.2, 1, 0), (1, 0.5, 1), (0.4, 0.5, 18)]:
            self.assertEqual(d.compare(p, a, h, r, p)[0][1].shape[1], k)
