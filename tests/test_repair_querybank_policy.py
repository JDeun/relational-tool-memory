import unittest

import numpy as np
import rtm_repair_querybank_policy as p


class Readout(unittest.TestCase):
    def test_controls(self):
        self.assertEqual(len(p.METHODS), 50)
        self.assertEqual(len(p.READERS), 25)
        self.assertEqual(len(set(p.METHODS)), 50)
        x = np.zeros((20, 128, 2, 2))
        x[8, :16, 0, 0] = 1
        x[18] = x[8]
        g = np.arange(128) // 16
        g = (g + 2) % 8
        ordinary = np.zeros(24)
        self.assertFalse(p.restoration(x, g, ordinary, ordinary).any())
        x[18, 15, 0, 0] = -1
        np.testing.assert_array_equal(
            p.restoration(x, g, ordinary, ordinary), [2, 0, 0, 1, 0, 0]
        )

    def test_banks(self):
        rng = np.random.default_rng(7171)
        raw = {
            "hidden": rng.normal(size=(128, 2, 5, 6)),
            "logits": np.zeros((20, 128, 2, 2)),
            "episode": np.zeros((20, 128, 2, 1)),
            "ordinaryError": np.zeros(24),
            "ordinaryFirst": np.zeros(24),
            "ordinaryLast": np.zeros(24),
        }
        raw["logits"][:, :, 0, 0] = np.arange(20)[:, None]
        raw["episode"][7, :, 0] = 1
        labels = p.src.STATES[:, np.arange(64) % 2] * np.tile([1, 1, -1, -1], 16)
        rows = np.zeros((6, 12, 128))
        rows[:, -1] = -0.2
        args = (
            raw,
            labels,
            rows,
            np.tile(np.arange(4), (128, 1)),
            np.arange(64) % 2,
            np.arange(128) // 16,
            np.zeros((8, 128)),
        )
        values, bank, _checks = p.decide(*args)
        self.assertEqual(bank.shape, (4, 25, 128))
        np.testing.assert_allclose(values[[24, 25, 49], 0], [0.5, 0.3, 31.2])
        np.testing.assert_allclose(values[:9, 0], [*range(8), 11])
        self.assertTrue((bank[:, 12] == -1).all())
