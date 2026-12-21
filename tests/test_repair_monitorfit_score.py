import unittest

import numpy as np
import rtm_repair_monitorfit_score as s
from rtm_repair_monitorfit_counts import reduce_votes
from rtm_repair_reproduce import compare


def random_bank():
    rng = np.random.default_rng(7331)
    idx = np.array(list(np.ndindex(8, 2, 8)))
    idx[:, 2] %= 2
    return np.stack([rng.permutation(idx) for _ in range(8)]), rng.integers(
        -1, 2, (8, 2, 4, 128, 85), dtype=np.int8
    )


class TestScore(unittest.TestCase):
    def test_shapes(self):
        idx, raw = random_bank()
        state = np.random.default_rng(17).integers(
            4, size=(8, 17, 16, 4, 2, 2, 16, 8), dtype=np.int8
        )
        compare(
            s.votes(idx, raw, state, s.weights(s.p.ENV)),
            reduce_votes(idx, raw, state, s.p.ENV),
        )

    def test_excluding_stress_from_gate(self):
        a = np.full((14, 8, 8, 2, 85), 0.5)
        a[:12, :, 0, :, 2] = 0.54
        a[12:, :, 0, :, 2] = 0
        result = s.summarize(a, s.p.fit()[0])
        self.assertTrue(result["trust"].all())
        self.assertTrue(result["internal"].all())
        self.assertEqual(result["mse"].shape, (14, 6, 2))
        a[11, :, 0, :, 2] = 0.48
        self.assertFalse(s.summarize(a, s.p.fit()[0])["trust"].any())
