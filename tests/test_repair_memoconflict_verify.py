"""Independent recheck probabilities on artificial operators and error flags."""

import unittest

import numpy as np
import rtm_repair_memoconflict_verify as audit


def _fixture():
    # Joint answers copy the past for reader 0 and the check for reader 1.
    v = np.zeros((2, 32, 2, 2, 2, 2, 2, 16), dtype=np.int8)
    for w in (0, 1):
        sign = 1 - 2 * w
        for method in (0, 11, 15):
            v[..., w, method] = sign
        v[..., w, 14] = -sign
        v[0, ..., w, 13] = sign
        v[1, ..., w, 13] = -sign
        v[..., w, 10] = -v[..., w, 13]
    return {"testPhi": np.tile(np.eye(2), (32, 3, 1, 1))}, {"paths": v}


class MemoConflictVerify(unittest.TestCase):
    def test_rankings_and_observed_bits(self):
        z = audit.decisions(*_fixture())
        np.testing.assert_array_equal(
            z["votes"][:, 3, 5, 1, 0], [[-1, -1, 1], [1, -1, 1], [0, -1, 1]]
        )
        np.testing.assert_array_equal(z["pick"][0, 0, 0, 1, 0], [1, 0.5, 0, 1, 1])
        np.testing.assert_array_equal(z["pick"][0, 0, 0, 3, 2], [0, 0.5, 1, 0, 0])
        np.testing.assert_array_equal(z["pick"][:, :, :, 2, 1], 0.5)
        np.testing.assert_array_equal(z["similarity"][3], np.eye(2))

    def test_exact_joint_expectations(self):
        d, x = _fixture()
        z = audit.decisions(d, x)
        y = audit.rebuild(z)
        a = y["expected"]
        for j, (p, q) in enumerate(
            ((0.05, 0.35), (0.1, 0.25), (0.2, 0.2), (0.25, 0.1), (0.35, 0.05))
        ):
            # A past error wins inspection when the other history is cleaner.
            disagreement = p * (1 - q) + (1 - p) * q
            inspected_bad = p * (2 - q - disagreement)
            self.assertAlmostEqual(a[0, 0, j, 0], 1 - p + inspected_bad / 2)
            self.assertAlmostEqual(a[0, 0, j, 1], 1 - p / 2)
            self.assertAlmostEqual(a[0, 1, j, 1], 1 - (p + 0.1) / 2)
            self.assertAlmostEqual(a[2, 0, j, 5], 1 - (p + q) / 2)
            np.testing.assert_allclose(a[1, :, j], 1 - q)
            np.testing.assert_allclose(a[:, :, j, 6], 1 - q)
        np.testing.assert_allclose(
            a[:, 2, :, :5], (a[:, 1, :, :5] + a[:, 1, :, 5:6]) / 2
        )
        np.testing.assert_allclose(a[:, :, :, 0] + a[:, :, :, 2], 2 * a[:, :, :, 1])
        np.testing.assert_array_equal(y["valid"], False)
        np.testing.assert_array_equal(y["prediction"], [True, False, True])
        audit.verify(d, x, z, y)

    def test_only_function_diagonal_and_correct_channel(self):
        d, x = _fixture()
        x["paths"][:, 0, 0, 1, 0] = 0
        x["paths"][0, 0, 1, 1, 1, 0, 0, 15] = 0
        z = audit.decisions(d, x)
        np.testing.assert_array_equal(z["votes"][0, 0, 6, 0, 1], [1, 0, -1])
        np.testing.assert_array_equal(z["votes"][0, 0, 7, 0, 1], [1, 1, -1])
        np.testing.assert_array_equal(z["pick"][0, 0, 6, 1, 1], [0, 0.5, 1, 0.5, 0.5])

    def test_hot_swapped_world_and_modified_scores(self):
        d, x = _fixture()
        z = audit.decisions(d, x)
        y = audit.rebuild(z)
        y["expected"][1, 0, 0, 0] += 0.01
        with self.assertRaises(AssertionError):
            audit.verify(d, x, z, y)
        x["paths"][1, 0, 1, 1, 1, 1, 1, 14] = 0
        with self.assertRaises(ValueError):
            audit.decisions(d, x)


if __name__ == "__main__":
    unittest.main()
