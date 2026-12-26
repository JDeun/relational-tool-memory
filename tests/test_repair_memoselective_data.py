import unittest

import numpy as np
import rtm_repair_memoselective_data as p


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
        self.assertEqual(p.SOURCES[-1], 7704)
        self.assertIn(7671, p.SOURCES)
