import unittest

import numpy as np
import rtm_repair_memoeditmap_data as p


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
        self.assertEqual(p.SOURCES[-1], 7753)
        self.assertIn(7671, p.SOURCES)

    def test_coverage(self):
        slots = p.INJECT
        self.assertEqual(len(np.unique(slots)), 24)
        np.testing.assert_array_equal(np.unique(slots // 4), np.arange(16))
        d = p.layouts()
        np.testing.assert_array_equal(np.bincount(d["liveWorld"][slots]), 6)
        np.testing.assert_array_equal(np.bincount(p.ROWS[d["liveRows"][slots], 1]), 12)
