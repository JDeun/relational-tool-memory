"""Synthetic R7571 checks, with no model or captured files."""

import unittest

import numpy as np
import rtm_repair_memoselect_verify as audit
from test_repair_memocenter_verify import _fixture as _center_fixture


def _fixture():
    d, raw = _center_fixture()
    for r in raw:
        r["weights"] = np.full((7, 4, 2, 1024, 3), 1 / 3, dtype=np.float32)
    z = audit.center.decisions(d, raw)
    z["stats"] = np.zeros((2, 8))
    return d, raw, z


class MemoSelectVerify(unittest.TestCase):
    def test_forecast_and_replay(self):
        d, raw, z = _fixture()
        y = audit.recount(z, raw)
        # The first reader follows only the first record. The mean error
        # is 19/100. Cosine is reversed on clean examples and ties on splits.
        np.testing.assert_array_equal(
            y["expected"], [[0.81, 0.5, 0.19, 0.19, 0.19, 0.5, 0.5, 0.19, 0.5, 0.5]] * 2
        )
        np.testing.assert_array_equal(y["function"][:, 0, 0], 1)
        np.testing.assert_array_equal(y["different"], 512)
        np.testing.assert_array_equal(y["adjusted"], 32 / 65536)
        np.testing.assert_array_equal(y["passed"], True)
        np.testing.assert_array_equal(y["accuracy"][1], 0.75)
        audit.verify(d, raw, z, y)
        with self.assertRaises(AssertionError):
            audit.verify(d, raw, z, dict(y, expected=y["expected"] + 1e-6))
        z["stats"][0, -1] = 0.00001
        with self.assertRaises(AssertionError):
            audit.verify(d, raw, z, y)

    def test_joint_error_not_product_of_marginal_averages(self):
        paths = np.zeros((2, 32, 2, 2, 2, 2, 2, 7, 10), dtype=np.int8)
        for method, state in enumerate((0, 1, 4, 5, 2, 3, 6)):
            paths[..., state, method] = [1, -1]
        rate = audit._expected(paths).sum((1, 2)) / audit._DEN
        # Both-wrong mass is (7+10+16+10+7)/2000. All non-target
        # responses tie, including every response in the last three methods.
        np.testing.assert_array_equal(
            rate[0, :7], [0.8225, 0.5825, 0.5825, 0.5125, 0.5, 0.5, 0.5]
        )

    def test_clean_gate_effect_threshold_and_language(self):
        points = np.zeros((2, 32, 2, 10), dtype=np.int64)
        points[..., 0] = 640  # exactly two percentage points after averaging
        points[..., 1] = 1
        points[:, :, 1, 2] = 640
        points[:, :, 0, 0] = 1280
        points[:, :, 0, 1:] += 640
        clean = np.zeros((2, 10))
        clean[:, 4] = [0.01, 0.01001]
        adjusted, passed = audit._contrasts(points, clean)
        np.testing.assert_array_equal(adjusted, 32 / 65536)
        self.assertFalse(passed[0, 0])
        self.assertFalse(passed[0, 1])
        self.assertTrue(passed[0, 2:].all())
        self.assertFalse(passed[1].any())

    def test_exact_zeros_and_singletons(self):
        _, raw, _ = _fixture()
        r = raw[0]
        w = r["weights"]
        w[0, 0, 0, 0] = [1, 0, 0]
        w[0, 0, 0, 1] = [0, 1, 0]
        w[0, 0, 1, 12] = [0, 0, 1]
        w[0, 0, 1, 13] = [0, 0.25, 0.75]
        w[0, 0, 1, 14] = [1e-8, 0.25, 0.75]
        w[0, 0, :, 4:12] = [0, 1, 0]  # slip requests
        w[0, 1] = w[1, 0] = [0, 1, 0]
        self.assertEqual(audit._usage(r), (4 / 1024, 2 / 1024))
        w[0, 0, 0, 0] = [0, 0, 0]
        with self.assertRaises(ValueError):
            audit._usage(r)

    def test_inconsistent_observations(self):
        _, raw, z = _fixture()
        z["paths"][0, 0, 0, 0, 0, 0, 0, 5, 0] = 0
        with self.assertRaises(AssertionError):
            audit.recount(z, raw)

    def test_same_style_moves_together(self):
        points = np.full((2, 32, 2, 10), 1000, dtype=np.int64)
        points[:, :16, :, 0] += 1000
        points[:, 16:, :, 0] -= 1000
        adj, passed = audit._contrasts(points, np.zeros((2, 10)))
        np.testing.assert_array_equal(adj, 1)
        self.assertFalse(passed.any())


if __name__ == "__main__":
    unittest.main()
