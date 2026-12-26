"""Synthetic checks for the fallback verifier. No captures are read."""

import unittest

import numpy as np
import rtm_repair_memofallback_policy as p
import rtm_repair_memofallback_score as s
import rtm_repair_memofallback_verify as v


def _source(margin):
    margin[..., 15] = margin[..., 13:15].mean(-1)
    return {
        "votes": np.where(np.abs(margin) <= 1e-12, 0, np.sign(margin)).astype(np.int8),
        "margin": margin,
        "passed": np.ones(2, dtype=bool),
    }


class VerifyFallback(unittest.TestCase):
    def test_border_and_order(self):
        x = np.zeros((2, 32, 2, 2, 17))
        x[..., :6] = [-4, -2, 0, 8, -3, 1]
        for i, direct in enumerate(
            [(1, 2), (-2, -3), (1e-12, 2), (-1e-12, -3), (4, -4), (0, 0)]
        ):
            x[:, i, ..., 13:15] = direct
        f = _source(x)
        z = v.decisions(f)
        np.testing.assert_array_equal(z["use"][0, :6, 0, 1], [0, 0, 1, 1, 1, 1])
        np.testing.assert_array_equal(z["vote"][:, 0], 1)
        np.testing.assert_array_equal(z["vote"][:, 1], -1)
        np.testing.assert_array_equal(z["vote"][0, 2, 0, 0], [-1, 1, -1, 0, 1, 1, -1])
        np.testing.assert_array_equal(z["vote"][1, 3, 1, 0], [-1, -1, -1, 0, 1, 1, -1])
        np.testing.assert_array_equal(z["vote"][1, 4, 0, 1], [-1, 0, -1, 0, 1, 1, -1])
        v._check(p.freeze(f), z)
        f["votes"][0, 0, 0, 0, 13] = -1
        with self.assertRaises(AssertionError):
            v.decisions(f)

    def test_gains_and_harm_do_not_cancel(self):
        x = np.zeros((2, 32, 2, 2, 17))
        x[..., 13:15] = 1
        x[:, 0, ..., 13:15] = 0
        x[:, 0, ..., 4] = 1
        z = v.decisions(_source(x))
        result = v.rebuild(z)
        np.testing.assert_array_equal(result["fixed"][:, 0], 2)
        np.testing.assert_array_equal(result["lost"][:, 0], 2)
        np.testing.assert_array_equal(result["calls"][0], [8, 0, 8, 8, 8, 8, 8])
        np.testing.assert_array_equal(result["diff"], 0)
        np.testing.assert_array_equal(result["exceed"], 2**32)
        np.testing.assert_array_equal(result["valid"], False)

    def test_joint_correction_and_language_veto(self):
        x = np.zeros((2, 32, 2, 2, 17))
        x[..., 4] = [1, -1]
        x[:, :, 1, :, 1] = [1, -1]
        f = _source(x)
        f["passed"][1] = False
        z = v.decisions(f)
        result = v.rebuild(z)
        np.testing.assert_array_equal(result["exceed"], 1)
        np.testing.assert_array_equal(result["adjusted"], 12 / 2**32)
        np.testing.assert_array_equal(result["valid"][0], [1, 0, 1, 1, 1, 1])
        np.testing.assert_array_equal(result["valid"][1], False)
        np.testing.assert_array_equal(
            result["omitted"][0, 0], [0.5, 0.25, 0.5, 0.5, 0.5, 0.5]
        )
        v._check(s.evaluate(p.freeze(f)), result)

    def test_mixed_outcomes(self):
        rng = np.random.default_rng(7446)
        x = rng.integers(-2, 3, (2, 32, 2, 2, 17)).astype(float)
        x[..., 13:15] = x[:1, :, :1, :, 13:15]
        f = _source(x)
        z = v.decisions(f)
        frozen = p.freeze(f)
        v._check(frozen, z)
        v._check(s.evaluate(frozen), v.rebuild(z))


if __name__ == "__main__":
    unittest.main()
