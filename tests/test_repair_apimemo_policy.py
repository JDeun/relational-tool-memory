"""Synthetic checks for the anonymous paired-display policy."""

import unittest
from unittest.mock import patch

import numpy as np
import rtm_repair_apimemo_policy as p


class Policy(unittest.TestCase):
    def test_design_pairs_and_displays(self):
        raw = np.zeros((25, 128, 2), np.float32)
        raw[:, 38, 0] = np.arange(25)
        raw[:, 38, 1] = 10
        raw[:, 39, 0] = 4
        raw[:, 39, 1] = 5
        paired = p.paired(raw)
        self.assertEqual(paired.shape, (32, 2, 2, 13))
        np.testing.assert_array_equal(paired[9, 1, 0], np.r_[0, 1:25:2] - 9)
        np.testing.assert_array_equal(paired[9, 1, 1], np.r_[0, 2:25:2] - 9)
        np.testing.assert_array_equal(paired[:, 0], 0)
        np.testing.assert_array_equal(paired[:, :, 0, 0], paired[:, :, 1, 0])
        with self.assertRaises(ValueError):
            p.paired(raw[:, :-1])

    def test_freeze_and_conflicting_record(self):
        runs = np.array(
            [
                ["('ab',)", "'ab'", "'ba'"],
                ["('cd',)", "'cd'", "'dc'"],
                ["('ef',)", "'ef'", "'fe'"],
            ]
        )
        d = {
            "runs": np.tile(runs, (32, 1, 1)),
            "rows": np.array(list(np.ndindex(32, 2, 2))),
        }
        x = np.zeros((25, 128, 2))
        x[7, 0, 0], x[8, 0, 1] = 1e-12, 2e-12
        checks = [np.array([1e-5, 0, 0, 0]), np.array([0, 0, 0, 1])]
        with patch.object(p.check, "physical", side_effect=checks):
            z = p.freeze(d, [{"logits": x}, {"logits": -x}])
        self.assertEqual(z["margin"].shape, (2, 32, 2, 2, 17))
        np.testing.assert_array_equal(z["passed"], [True, False])
        np.testing.assert_array_equal(z["votes"][:, 0, 0, :, 4], [[0, -1], [0, 1]])
        np.testing.assert_array_equal(z["votes"][..., 0, 13:16], 1)
        np.testing.assert_array_equal(z["votes"][..., 1, 13:16], -1)
        r = z["margin"]
        np.testing.assert_array_equal(r[0, ..., 13:], r[1, ..., 13:])
        np.testing.assert_array_equal(r[:, :, 0, :, 13:], r[:, :, 1, :, 13:])
        np.testing.assert_allclose(r[..., 16], (r[..., ::-1, 13] + r[..., 14]) / 2)


if __name__ == "__main__":
    unittest.main()
