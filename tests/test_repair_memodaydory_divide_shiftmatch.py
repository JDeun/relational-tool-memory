"""Check conditional-shift diagnostics on synthetic scores only."""

import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
from rtm_repair_memodaydory_divide_shiftmatch import contrast, report


class ConditionalComparison(unittest.TestCase):
    def setUp(self):
        self.mask = (np.arange(32) < 12).reshape(8, 4)
        self.yes = np.zeros((8, 4, 2), dtype=bool)
        self.s = np.zeros((27, 8, 4, 2), dtype=np.float32)
        self.s[2] = [-0.5, -0.5]
        self.s[8] = [-0.25, -0.75]
        self.s[18, self.mask] = [0.25, -0.25]
        for i, b in ((24, 0.4), (25, 0.8)):
            self.s[i] = self.s[2]
            self.s[i, self.mask] += b

    def test_order_and_boundary(self):
        rows = contrast(self.s, self.yes, self.mask)
        self.assertEqual(rows["start2_candidate"]["order"], 12)
        self.assertEqual(rows["start2_candidate"]["minimum"], 12)
        self.assertEqual(rows["start8_candidate"]["minimum"], 0)
        self.assertEqual(rows["start2_truth"]["large"], 24)
        self.assertEqual(rows["start8_truth"]["unchanged"], 0)

    def test_reject_changed_controls(self):
        self.s[24, 0, 1, 1] = 1
        with self.assertRaises(ValueError):
            contrast(self.s, self.yes, self.mask)
        with self.assertRaises(ValueError):
            contrast(self.s, self.yes, ~self.mask)

    def test_require_preceding_audit(self):
        with tempfile.TemporaryDirectory() as temp:
            folder = Path(temp)
            (folder / "opposite.json").write_text('{"seal":"test"}')
            with (
                patch("rtm_repair_memodaydory_divide_opposite.report", return_value={}),
                self.assertRaises(ValueError),
            ):
                report(folder, "test")
