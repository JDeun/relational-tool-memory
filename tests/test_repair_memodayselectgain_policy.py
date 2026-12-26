import unittest

import numpy as np
from rtm_repair_memodayselectgain_policy import combine
from rtm_repair_memodayselectgain_score import outcomes
from rtm_repair_memodayselectgain_verify import contexts, paths


class Select(unittest.TestCase):
    def test_policy(self):
        rng = np.random.default_rng(958601)
        a, b = rng.normal(size=(2, 8, 3, 16, 16)).astype(np.float32)
        use = rng.random((3, 16, 16)) > 0.5
        grids = combine(a, b, use)
        np.testing.assert_array_equal(grids, paths(a, b, use))
        np.testing.assert_array_equal(grids[0, 0][~use[0]], a[0, 1][~use[0]])
        np.testing.assert_array_equal(grids[24, 0][~use[0]], a[0, 0][~use[0]])
        with self.assertRaises(ValueError):
            combine(a, b, use.astype(int))

    def test_history(self):
        rng = np.random.default_rng(958701)
        ticks = np.tile(
            rng.integers(0, 3, size=(5, 6, 2, 2, 2, 32)) * 4, (1, 1, 1, 1, 2, 1)
        )
        scores = rng.normal(size=(2, 26, 3, 16, 16))
        labels = rng.normal(size=(16, 16, 2)) > 0
        facts = rng.choice([1, -1], size=(6, 2, 32))
        data = {"ticks": ticks, "scores": scores}
        a, b, c = outcomes(data, facts, labels)
        for x, y in zip((a, b), contexts(scores, ticks, facts, labels), strict=True):
            np.testing.assert_array_equal(x, y)
        self.assertTrue(c)
        ticks[0, 0, 0, 0, 2, 0] = (ticks[0, 0, 0, 0, 0, 0] + 4) % 12
        self.assertFalse(outcomes(data, facts, labels)[2])
        ticks[0, 0, 0, 0, 2, 0] = 5
        with self.assertRaises(ValueError):
            outcomes(data, facts, labels)
