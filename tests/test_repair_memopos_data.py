import unittest

import numpy as np
import rtm_repair_memopos_data as d


class TestPanel(unittest.TestCase):
    def test_reject_overlap(self):
        def panel(start):
            return {
                "operators": np.arange(start, start + 64).reshape(32, 2),
                "runs": np.arange(start, start + 288).reshape(32, 3, 3),
            }

        d.unique(panel(0), [panel(400)])
        with self.assertRaises(ValueError):
            d.unique(panel(0), [panel(3)])
        with self.assertRaises(ValueError):
            d.unique(panel(0), [panel(102)])

    def test_gated_layout(self):
        self.assertEqual(d.ROWS.shape, (1024, 6))
        self.assertTrue((d.ROWS[::2, -1] == 0).all())
