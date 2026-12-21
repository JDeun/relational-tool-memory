import unittest

import numpy as np
import rtm_repair_twinprobe_score as s
from rtm_repair_reproduce import compare
from rtm_repair_twinprobe_counts import reduce_votes
from test_repair_monitorfit_score import random_bank


class Comparison(unittest.TestCase):
    def test_votes(self):
        idx, x = random_bank()
        state = np.random.default_rng(35).integers(
            4, size=(8, 136, 4, 2, 2, 16, 5), dtype=np.int8
        )
        args = idx, x, state, s.p.p.ENV
        compare(s.evaluate(*args), reduce_votes(*args))

    def test_policy(self):
        a = np.full((14, 8, 5, 2, 85), 0.5)
        b = np.full((14, 8, 8, 2, 85), 0.5)
        a[:, :, 0, :, 2] = 0.54
        self.assertTrue(s.summarize(a, b)["trust"].all())
        b[:12, :, 0, :, 2] = 0.55
        z = s.summarize(a, b)["trust"]
        self.assertFalse(z[:, 0].any())
        self.assertTrue(z[:, 1:].all())
