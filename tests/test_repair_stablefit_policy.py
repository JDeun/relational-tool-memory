import unittest

import numpy as np
import rtm_repair_stablefit_policy as p


class Stable(unittest.TestCase):
    def test_zero_and_disagree(self):
        state = np.zeros(p.prior.prev.PATH, int)
        use = np.ones_like(state)
        x = np.ones((6, 4, 128, 2))
        x[5, 0, :, 0] = -1
        scores, actions = p.choose(x, np.arange(128) % 16, state, use)
        self.assertTrue((actions[1] == [0, 1]).all())
        self.assertTrue((actions[0] == [1, 0]).all())
        self.assertFalse(p.choose(x * 1e-12, np.zeros(128, int), state, use)[0].any())
        self.assertFalse(p.choose(x, np.zeros(128, int), state, use * 0)[1].any())
        self.assertTrue(scores[1:].all())

    def test_signs(self):
        d = p.dev.prior.load_data()[0]
        rng = np.random.default_rng(7306)
        h = rng.normal(size=(128, 2, 5, 6)).astype("f")
        w = rng.normal(size=(6, 6))
        x = p.directions(d, h, w)
        idx = d["index"].copy()
        idx[:, 2] = 1 - idx[:, 2]
        np.testing.assert_array_equal(x, p.directions({**d, "index": idx}, h, w))
        np.testing.assert_allclose(
            x, -p.directions({**d, "receipt": -d["receipt"]}, h, w)
        )

    def test_distinct_widths(self):
        rows = [
            {"stable": np.ones(2, bool), "subsets": np.zeros((5, width))}
            for width in (1024, 1536)
        ]
        t = p.package(rows, ("qwen", "gemma"))
        self.assertEqual(t["subsetsqwen"].shape, (5, 1024))
        self.assertEqual(t["subsetsgemma"].shape, (5, 1536))
        self.assertEqual(t["stable"].shape, (2, 2))
