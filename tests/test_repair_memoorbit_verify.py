"""Synthetic orbit verification with explicit display signs and exact credits."""

import unittest

import numpy as np
import rtm_repair_memoorbit_verify as audit


def _fixture():
    margins = np.zeros((2, 64, 8, 4, 18))
    votes = np.zeros((5,) + margins.shape, dtype=np.int8)
    worlds = np.array([1, -1, -1, 1])
    for c, sign in enumerate([1, -1, -1, 1] * 2):
        margins[0, :, c, :, 0] = sign * worlds
        votes[:, 0, :, c, :, 0] = sign * worlds

    # One informative display for one language and one family.
    margins[0, :4, 0, :, 1] = worlds
    for scheme, signs in enumerate(
        [[1, 0, 0, 0], [1, 0, 0, 1], [1, 0, -1, 0], [1, -1, 0, 0], [1, -1, -1, 1]]
    ):
        for c, sign in enumerate(signs):
            votes[scheme, 0, :4, c, :, 1] = sign * worlds

    # Giving a constant displayed answer disagrees under single flips.
    margins[1, ..., 2] = 1
    votes[:2, 1, ..., 2] = 1
    y = {
        "expected": np.full((5, 2, 18), 0.5),
        "groups": np.full((5, 2, 16, 18), 0.5),
        "language": np.full((5, 2, 2, 18), 0.5),
        "domain": np.full((5, 2, 2, 18), 0.5),
    }
    for values in y.values():
        values[:, 0, ..., 0] = 1
    family_lift = np.array([1, 2, 2, 2, 4]) / 16
    y["groups"][:, 0, 0, 1] += family_lift
    y["expected"][:, 0, 1] += family_lift / 16
    y["language"][:, 0, 0, 1] += family_lift / 8
    y["domain"][:, 0, 0, 1] += family_lift / 8
    y["inconsistent"] = np.zeros_like(y["expected"])
    y["inconsistent"][:4, 0, 1] = 4 / 128
    y["inconsistent"][:2, 1, 2] = 1
    return {"margins": margins}, {"vote": votes}, y


class OrbitVerifyTest(unittest.TestCase):
    def test_independent_credits_and_display_coverage(self):
        x, z, y = _fixture()
        result = audit.verify(x, z, y)
        for key in y:
            np.testing.assert_array_equal(result[key], y[key])

    def test_means_precede_thresholding(self):
        x = np.zeros((2, 64, 8, 4, 18))
        x[1, 40, 4:, 3, 17] = [1, 2, 3, 4]
        x[1, 40, :4, 3, 17] = [1e-12, -1e-12, -1e-12, 1e-12]
        x[1, 40, 0, 3, 16] = -3e-12
        votes = audit._rebuild(x)
        np.testing.assert_array_equal(votes[:, 1, 40, :4, 3, 17], 0)
        np.testing.assert_array_equal(votes[:, 1, 40, 0, 3, 16], [-1, -1, -1, -1, 0])
        np.testing.assert_array_equal(
            votes[:, 1, 40, 4:, 3, 17],
            [[1, 1, 1, 1], [1, 1, 1, 1], [-1, -1, 1, 1], [-1, 1, -1, 1], [0] * 4],
        )

    def test_reject_modified_votes_rates_and_malformed_inputs(self):
        x, z, y = _fixture()
        y["inconsistent"][0, 0, 1] = 0
        with self.assertRaises(AssertionError):
            audit.verify(x, z, y)
        z["vote"][4, 1, 45, 6, 1, 3] = 1
        with self.assertRaisesRegex(AssertionError, "vote"):
            audit.verify(x, z, y)
        with self.assertRaises(ValueError):
            audit._rebuild(x["margins"][:, :-1])
        x["margins"][0, 0, 0, 0, 0] = np.nan
        with self.assertRaises(ValueError):
            audit.verify(x, z, y)


if __name__ == "__main__":
    unittest.main()
