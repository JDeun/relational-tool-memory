import tempfile
import unittest
from pathlib import Path

import numpy as np
import rtm_carry_online_budget_confirmation_cross_read as r


class CrossRead(unittest.TestCase):
    def test_mask_and_rotation(self):
        a = np.zeros((8, 2, 8))
        a[:, 0, 4:7] = [1, 2, 3]
        a[:, 1] = np.arange(8)
        x = r.orient(a).numpy()
        np.testing.assert_array_equal(x[1, 0, 0, 4:7], [3, 1, 2])
        np.testing.assert_array_equal(x[2, 0, 0, 4:7], [2, 3, 1])
        for v in x:
            np.testing.assert_array_equal(v[:, 1], a[:, 1])
        a[0, 0, 2] = 0.2
        with self.assertRaises(ValueError):
            r.orient(a)

    def test_replay_without_overwrite(self):
        with tempfile.TemporaryDirectory() as tmp:
            f = Path(tmp) / "test.npz"
            dig = r.write_arrays(f, a=[2])
            self.assertEqual(dig, r.write_arrays(f, a=[2]))
            with self.assertRaises(AssertionError):
                r.write_arrays(f, a=[6])
            self.assertEqual(dig, r.sha(f))

    def test_distinct_removal_errors(self):
        from unittest.mock import patch

        import rtm_carry_online_budget_confirmation_hidden as h
        import torch

        z = torch.zeros(1, 2, 8)
        with patch.object(h, "check", return_value=[0.0, 0.0, 2e-13, 3e-13]):
            err = r.sample(None, None, False, z, [1.0], torch.ones(2, 8, 8), None, None)
        self.assertEqual(err["relationOff"], 2e-13)
        self.assertEqual(err["experienceOff"], 3e-13)
