import unittest

import numpy as np
import rtm_repair_unique_policy as p


class Trust(unittest.TestCase):
    def test_groups(self):
        x = np.ones((256, 2))
        x[0] = [-1, 1]
        x[1] = [0, 1]
        pooled = np.ones((4, 256))
        pooled[1] *= -1
        g = p.agreement(x, pooled)
        self.assertFalse(g[:, 1].any())
        np.testing.assert_array_equal(g[:, 0], [False, False, True, False])
        np.testing.assert_array_equal(g[:, 2], [True, True, False, False])

    def test_held_out_combination(self):
        rng = np.random.default_rng(7084)
        route = np.array(list(np.ndindex(8, 2, 16)))[:, :2]
        raw = {
            k: rng.normal(size=shape)
            for k, shape in [
                ("parts", (256, 3, 16)),
                ("historyParts", (64, 3, 16)),
                ("logits", (11, 256, 2, 2)),
                ("score", (11, 256, 3)),
            ]
        }
        for key in ("ordinaryError", "ordinaryFirst", "ordinaryLast"):
            raw[key] = np.zeros(24)
        beta = np.zeros((8, 3, 7))
        beta[:, 1, 0] = 80
        beta[:, 1, 4] = 2
        h = rng.normal(size=(4, 256))
        choice, value, _, _, _ = p.decisions(raw, route, h, beta, np.ones(8))
        self.assertEqual(choice.shape, (4, 15, 256))
        np.testing.assert_allclose(value[:, 13], 2 * h)
        np.testing.assert_allclose(value[:, 14], np.tanh(h) + value[:, 3])
        np.testing.assert_array_equal(value[:, 9], p.margin(raw["logits"])[5:9])
        with self.assertRaises(ValueError):
            p.decisions(raw, route[:, :1], h, beta, np.ones(8))

    def test_pair_identity(self):
        rng = np.random.default_rng(7075)
        x = rng.normal(size=(64, 3, 8))
        d = p.individual(
            {"historyParts": x, "parts": x},
            np.array(list(np.ndindex(8, 2, 2, 2)))[:, :2],
        )
        np.testing.assert_allclose(
            d[np.arange(64), np.arange(64) % 2], 1 - 2 * ((np.arange(64) // 2) % 2)
        )
