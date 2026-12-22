import unittest

import numpy as np
import rtm_repair_memoresidual_data as p


class TestData(unittest.TestCase):
    def test_displays(self):
        np.testing.assert_array_equal(
            p.ROWS, np.array(list(np.ndindex(64, 2, 2, 2, 2)))
        )
        np.testing.assert_array_equal(p.WORLDS, np.array(list(np.ndindex(2, 2))))

    def test_live(self):
        d = p.layouts()
        np.testing.assert_array_equal(p.ROWS[d["liveRows"], 0], np.arange(64))
        np.testing.assert_array_equal(np.bincount(d["liveWorld"]), [16] * 4)

    def test_lineage(self):
        self.assertEqual(p.SOURCES[-7], 7737)
        self.assertIn(7671, p.SOURCES)

    def test_coverage(self):
        slots = p.INJECT
        self.assertEqual(len(np.unique(slots)), 24)
        np.testing.assert_array_equal(np.unique(slots // 4), np.arange(16))
        d = p.layouts()
        np.testing.assert_array_equal(np.bincount(d["liveWorld"][slots]), 6)
        np.testing.assert_array_equal(np.bincount(p.ROWS[d["liveRows"][slots], 1]), 12)

    def test_signed(self):
        h = np.repeat(np.eye(64), 16, 0)
        e = np.zeros((4, 1024, 2, 6))
        e[..., 3] = 1 - 2 * (p.WORLDS[:, None, :] ^ p.ROWS[None, :, 2:4])
        x, y = p.design(h, e)
        np.testing.assert_array_equal(x, np.eye(64))
        np.testing.assert_allclose(y[:, 0], 1)
        np.testing.assert_array_equal(y[:, 1:], 0)
        with self.assertRaises(ValueError):
            p.design(0 * h, e)

    def test_centered(self):
        x = np.repeat([[-1.0], [1.0]], 32, 0)
        y = np.tile(x, (1, 3))
        mean, w = p.fit([(x + 1, y + 1)] * 3)
        np.testing.assert_array_equal(mean, 1)
        np.testing.assert_allclose(w, 192 / 192.125)
        with self.assertRaises(ValueError):
            p.fit([(x, y)])
