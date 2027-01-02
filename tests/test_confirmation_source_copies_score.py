import unittest
from unittest.mock import patch

import numpy as np
import rtm_carry_online_budget_confirmation_source_copies_score as run


class TestConditionalAcquisition(unittest.TestCase):
    def test_bad_lock_blocks_target_access(self):
        with (
            patch.object(run, "FORECAST", "0" * 64),
            patch.object(run, "targets") as fetch,
        ):
            with self.assertRaisesRegex(ValueError, "Unrecognized prior"):
                run.report(True)
            fetch.assert_not_called()

    def test_duplicate_acquisition_blocked(self):
        with (
            patch.object(run, "DEST", run.run.DEST),
            patch.object(run.run.tools, "_execute") as f,
        ):
            with self.assertRaises(FileExistsError):
                run.targets([(0, 0)], [0])
            f.assert_not_called()

    def test_counterfactual_switches_only_one_axis(self):
        def observe(row, bits, toggle, marker, *, target):
            self.assertTrue(target)
            return toggle ^ ((bits >> 4) & row[4]) ^ ((bits >> 5) & row[5])

        with (
            patch.object(run.run.tools, "_execute", side_effect=observe),
            patch.object(run, "DEST") as dest,
        ):
            dest.exists.return_value = False
            dest.with_suffix.return_value.exists.return_value = False
            y = run.targets([(0, 1), (2, 0)], [16, 16])
            np.testing.assert_array_equal(y, [[[0, 1], [1, 0]], [[0, 0], [1, 1]]])
