"""Synthetic tests of agreement, replacement quality and paired decisions."""

import unittest

import numpy as np
import rtm_repair_memopriority_verify as verify


def fixture():
    # Reader zero follows the second record unless priority is explicit.
    # Every other reader abstains, for a constant half-point per answer.
    shape = (2, 8, 32, 8)
    joint = np.zeros((*shape, 2, 2), dtype=np.int8)
    joint[:, 0] = [1, -1]
    weighted = np.zeros((*shape, 2, 2, 2), dtype=np.int8)
    weighted[:, 0, :, :, 0, :, :] = np.array([[1], [-1]])
    weighted[:, 0, :, :, 1, :, :] = [1, -1]
    return {
        "joint": joint,
        "weighted": weighted,
        "alone": joint.copy(),
        "past": np.ones((2, 32, 8, 2, 2)),
        "rates": np.array(
            [[0.05, 0.35], [0.1, 0.25], [0.2, 0.2], [0.25, 0.1], [0.35, 0.05]]
        ),
        "readers": np.array(verify.METHODS[:8]),
    }


class MemoPriorityVerify(unittest.TestCase):
    def test_agreement_and_policy_margins(self):
        z = fixture()
        y = verify.rebuild(z)
        for j, (p, q) in enumerate(z["rates"]):
            # On disagreement the primary uses the untouched second record.
            same_clean = 1 - p + p * (1 - q)
            same_noisy = 0.9 * (1 - p) + (0.1 * (1 - p) + 0.9 * p) * (1 - q)
            agree = np.array([same_clean, same_noisy, (same_noisy + 1 - p) / 2])
            latest = np.array([1, 0.9, (0.9 + 1 - p) / 2])
            reference = y["expected"][0, 0, :, j]
            np.testing.assert_allclose(reference[:, 0], agree)
            np.testing.assert_allclose(reference[:, [1, 4, 5]], 1 - q)
            np.testing.assert_allclose(reference[:, 2], latest)
            np.testing.assert_allclose(reference[:, 3], 1 - q + latest - agree)
            np.testing.assert_allclose(reference[:, 6], latest)
        np.testing.assert_allclose(y["expected"][:, 1:], 0.5)
        np.testing.assert_array_equal(y["movement"][:, 0], 0.5)
        np.testing.assert_array_equal(y["movement"][:, 1:], 0)
        np.testing.assert_array_equal(y["p"], 2 / 65536)
        np.testing.assert_array_equal(y["adjusted"], 44 / 65536)
        # The primary wins under noisy replacement but loses more than
        # half a point per hundred to two alternatives under perfect reruns.
        np.testing.assert_array_equal(
            y["passed"], [[True, False, True, False] + [True] * 7] * 2
        )
        verify.verify(z, y)
        with self.assertRaises(AssertionError):
            verify.verify(z, dict(y, passed=~y["passed"]))

    def test_slot_ties_and_copy_branch(self):
        z = fixture()
        first = verify.rebuild(z)["expected"]
        z["past"].fill(0.0)
        second = verify.rebuild(z)["expected"]
        z["past"].fill(0.5)
        both = verify.rebuild(z)["expected"]
        np.testing.assert_allclose(both, (first + second) / 2, atol=1e-12)
        for j, (p, q) in enumerate(z["rates"]):
            np.testing.assert_allclose(second[0, 0, :, j, 4], 1 - p)
            np.testing.assert_allclose(second[0, 0, :, j, 5], 1 - q)
            for k in (0, 1, 2, 3, 6):
                np.testing.assert_allclose(
                    second[0, 0, :, j, k], [1, 0.9, (0.9 + 1 - q) / 2]
                )

    def test_paired_styles_and_language_requirements(self):
        points = np.zeros((2, 8, 32, 8, 7), dtype=np.int64)
        points[0, 0, :, :4, 0] = 160000
        points[1, 0, :16, :, 0] = 160000
        points[1, 0, 16:, :, 1:] = 160000
        points[1, 1:, 16:, :, 0] = 160000
        p, adjusted, passed = verify._tests(points, np.zeros((2, 8, 3, 7)))
        np.testing.assert_array_equal(p[1], 1)
        np.testing.assert_array_equal(adjusted[0], 44 / 65536)
        self.assertFalse(passed.any())

    def test_invalid_assignments(self):
        for key in ("joint", "weighted", "alone", "rates", "past"):
            with self.subTest(key=key):
                z = fixture()
                z[key].flat[0] = 2
                with self.assertRaises(ValueError):
                    verify.rebuild(z)
        z = fixture()
        z["past"][1, 1, 1, 0, 1] = 0.5
        with self.assertRaises(ValueError):
            verify.rebuild(z)
        z = fixture()
        z["readers"] = z["readers"][::-1]
        with self.assertRaises(ValueError):
            verify.rebuild(z)
