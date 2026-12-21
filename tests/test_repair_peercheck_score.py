import unittest

import numpy as np
import rtm_repair_peercheck_score as s
from rtm_repair_peercheck_counts import reduce_votes
from rtm_repair_reproduce import compare


class Grade(unittest.TestCase):
    def test_conditional(self):
        rng = np.random.default_rng(7322)
        idx = np.array(list(np.ndindex(8, 2, 8)))
        idx[:, 2] %= 2
        index = np.stack([rng.permutation(idx) for _ in range(7)])
        raw = rng.integers(-1, 2, (7, 2, 4, 128, 85), dtype=np.int8)
        state = rng.integers(4, size=(7, 16, 4, 2, 2, 16, 8), dtype=np.int8)
        compare(
            s.evaluate(index, raw, state, s.p.fit()[0]), reduce_votes(index, raw, state)
        )

    def test_breakdown(self):
        a = np.full((4, 7, 8, 2, 85), 0.5)
        a[:, :, 0, :, 2] = 0.55
        self.assertTrue(s.summarize(a)["trust"].all())
        a[1, :, 0, :, 2] = 0.48
        self.assertFalse(s.summarize(a)["trust"].any())
