"""Synthetic upper bounds and reconstructed policies without any captures."""

import unittest

import numpy as np
import rtm_repair_memorepeatcap_verify as audit


def _fixture():
    v = np.zeros((3, 32, 8, 2, 2, 3), dtype=np.int8)
    # Reader zero copies only the past, reader one only the first check,
    # and the comparison reader always ties.
    v[0, ..., 0] = np.array([1, -1])[:, None]
    v[1, ..., 0] = [1, -1]
    pick = np.empty((3, 32, 8, 2, 2, 6))
    pick[:] = [0, 0.5, 1, 0, 1, 0]
    return {
        "votes": v,
        "pick": pick,
        "rates": np.array(
            [[0.05, 0.35], [0.1, 0.25], [0.2, 0.2], [0.25, 0.1], [0.35, 0.05]]
        ),
    }


class MemoRepeatCapVerify(unittest.TestCase):
    def test_pooled_rates_and_known_environment(self):
        old = _fixture()
        y = audit.rebuild(old)
        # Under the five-rate mixture the error mass of agreement is .025,
        # and disagreement occurs with probability .33. For a noisy repeat,
        # retaining agreement and refreshing disagreement gives 1-.025-.033.
        for k in range(2):
            np.testing.assert_allclose(y["cap"][k, :, 0], [1, 0.942, 0.876])
            np.testing.assert_array_equal(y["cap"][k, :, 0], y["cap"][k, :, 1])
            # With known 5% vs 35%, even the disagreeing pair is best left alone
            # for the more reliable record. Its gain in this one environment is .004.
            np.testing.assert_allclose(y["known"][k, :, 0], [1, 0.9428, 0.8764])
            np.testing.assert_allclose(y["shared"][k], y["cap"][k] - 0.5)
            np.testing.assert_allclose(y["gain"][k], y["shared"][k])
        np.testing.assert_array_equal(y["means"][2], 0.5)
        np.testing.assert_allclose(y["means"][0, :, 2], [1, 0.9, 0.855])
        np.testing.assert_allclose(y["means"][0, :, 3], 0.81)
        np.testing.assert_allclose(y["means"][0, :, 1], [0.905, 0.855, 0.8325])
        np.testing.assert_allclose(y["means"][:2, :, 6], 0.81)

    def test_shared_maximum_differs_from_fixed_comparison(self):
        old = _fixture()
        old["votes"][2] = old["votes"][0]
        y = audit.rebuild(old)
        np.testing.assert_array_equal(y["shared"][0], 0)
        np.testing.assert_allclose(y["gain"][0, 0], 0.19)
        np.testing.assert_allclose(y["shared"][1, 0], 0.19)
        np.testing.assert_array_equal(y["known"] >= y["cap"], True)

    def test_optional_repeat_and_mixture(self):
        old = _fixture()
        old["votes"][2, ..., 0] = [[1, 0], [0, -1]]
        y = audit.rebuild(old)
        self.assertGreater(y["cap"][2, 1, 1], y["cap"][2, 1, 0])
        np.testing.assert_allclose(
            y["means"][:, 2], (y["means"][:, 1] + y["means"][:, 1, 6:]) / 2
        )
        self.assertTrue((y["means"][..., :6] <= y["cap"][..., :1] + 1e-12).all())
        self.assertTrue((y["means"][..., 6] <= y["cap"][..., 1] + 1e-12).all())

    def test_verify_detects_projection_or_bound_drift(self):
        old = _fixture()
        z = {k: a.copy() for k, a in audit.decisions(old).items()}
        y = audit.rebuild(old)
        audit.verify(old, z, y)
        y["shared"][1, 0, 0] += 0.001
        with self.assertRaises(AssertionError):
            audit.verify(old, z, y)
        z["votes"].flat[0] = 0
        with self.assertRaises(AssertionError):
            audit.verify(old, z, audit.rebuild(old))


if __name__ == "__main__":
    unittest.main()
