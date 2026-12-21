import unittest

import numpy as np
import rtm_repair_ruletiming_score as s


class Pairs(unittest.TestCase):
    def test_mean(self):
        idx = np.array(list(np.ndindex(8, 2, 8)))
        idx[:, 2] %= 2
        raw = np.zeros((2, 4, 2, 128, 251), np.int8)
        raw[:, 0, :, :, 3] = 1 - 2 * idx[:, 2]
        raw[0, :, :, :, 249] = 2 * idx[:, 2] - 1
        mix = np.full((12, 16, 4, 2), 0.25)
        g = s.paired(idx, raw, {"mix": mix, "shuffled": mix}, [249, 8])
        self.assertEqual(g.shape, (2, 12, 8, 2, 2, 2))
        np.testing.assert_allclose(g[..., 0], 0.625)
        np.testing.assert_allclose(g[0, ..., 1], 0)
        np.testing.assert_allclose(g[1, ..., 1], 0.5)

    def test_gate(self):
        g = np.full((2, 2, 12, 8, 2, 2, 2), 0.5)
        g[1, ..., 0, 0, 0] = 0.52

        def flags():
            return s.gates(g, np.ones(2, bool))

        self.assertTrue(flags()["timing"].all())
        self.assertTrue(flags()["transfer"].all())
        g[1, 1, 0, :, 0, 1, 0] = 0.54
        np.testing.assert_array_equal(flags()["timing"], [True, False])
