import unittest

import numpy as np
import rtm_repair_anchorkey_policy as policy


class CandidateChoice(unittest.TestCase):
    def test_combined_difference(self):
        x = np.array([[[4.0, 1.0], [6.0, 4.0]], [[2.0, 0.0], [5.0, 3.0]]])
        r, b = policy.paired(x, x)
        np.testing.assert_array_equal(r, [1, 0])
        np.testing.assert_array_equal(b, [[-1, -1], [-1, -1]])
        rr, bb = policy.paired(x[:, ::-1], x[:, ::-1])
        np.testing.assert_array_equal(rr, -r)
        np.testing.assert_array_equal(bb, -b)
        with self.assertRaises(ValueError):
            policy.paired(x, x * np.nan)

    def test_exact_read(self):
        d, u, z = policy.read.layer.rows(64).T
        raw = {}
        for k in policy.src.MODES:
            step = 8 if k in ("blank", "keyOnly") else 1
            raw[k + "Plane"] = np.column_stack([u, u * z])[::step]
            raw[k + "Logits"] = np.column_stack([d, -d])[::step]
        y, r, b = policy.predictions(raw, np.array([-1, 0, 0.8, 1]))
        for j in (1, 2, 5):
            np.testing.assert_array_equal(y[0], y[j])
            np.testing.assert_array_equal(r[0], r[j])
        for j in range(1, 6):
            np.testing.assert_array_equal(b[0], b[j])
        self.assertEqual(y.shape, (6, 4, 2, 2, 2, 64, 2))
