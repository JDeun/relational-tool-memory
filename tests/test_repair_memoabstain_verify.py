"""Synthetic request probabilities and exact policy counts for R7520."""

import unittest

import numpy as np
import rtm_repair_memoabstain_verify as audit


def _fixture():
    t = np.tile([1.0, -1.0], (2, 32, 2, 1))
    t[1] *= -1
    q = np.zeros((2, 32, 2, 2, 4))
    q[:, :16, ..., 1] = [1, -1]
    q[:, 16:, ..., 1] = [-0.01, 0.01]
    parsed = np.tile([1, -1], (32, 2, 1))
    gates = np.zeros((2, 32, 2, 2, 2, 4), dtype=bool)
    gates[..., 2] = (q[..., None, :, 1] < -1e-12) == (parsed[None, ..., None] < 0)
    paths = np.zeros((2, 32, 2, 2, 2, 2, 2, 16), dtype=np.int8)
    for k in (0, 4, 5):
        paths[..., k] = [1, -1]
    return {"requested": t}, {
        "questions": q,
        "parsed": parsed,
        "paths": paths,
        "gates": gates,
    }


class MemoAbstainVerify(unittest.TestCase):
    def test_fit_and_policy(self):
        old, x = _fixture()
        z = audit.decisions(old, x)
        a = z["slope"][0, 0]
        self.assertAlmostEqual(a, 64 / (1 + np.exp(a)), places=12)
        np.testing.assert_array_equal(z["slope"][1], 0)
        np.testing.assert_array_equal(z["prob"][1], 0.5)
        np.testing.assert_array_equal(z["use"][0, 0, 0], np.eye(2, dtype=bool))
        y = audit.rebuild(z)
        np.testing.assert_array_equal(y["counts"], [[32, 32], [0, 0]])
        np.testing.assert_array_equal(y["accuracy"][0], [[0.875, 0.75, 0.75, 0.75]] * 3)
        np.testing.assert_array_equal(y["accuracy"][1], 0.75)
        np.testing.assert_array_equal(y["valid"], [[True] * 3, [False] * 3])
        audit.verify(old, x, z, y)
        z["prob"][0, 0, 0, 1, 1] += 0.01
        with self.assertRaises(AssertionError):
            audit.verify(old, x, z, y)

    def test_per_language_matching_and_ties(self):
        old, x = _fixture()
        x["questions"][0, :, 1, :, 1] = 0
        x["gates"][0, :, 1, :, :, 2] = np.array([[True, True], [False, False]])
        x["paths"][0, ..., 4] = 0
        z = audit.decisions(old, x)
        y = audit.rebuild(z)
        np.testing.assert_array_equal(y["counts"][0], [32, 0])
        np.testing.assert_array_equal(y["language"][0, 1, :, 3], 0.75)
        np.testing.assert_array_equal(
            y["language"][0, 0, 1], [0.75, 0.75, 0.625, 0.6875]
        )
        np.testing.assert_array_equal(y["valid"][0], [True, False, True])
        self.assertEqual(y["accuracy"][0, 0, 0], 0.8125)

    def test_no_fitting_to_current_scores(self):
        old, x = _fixture()
        z = audit.decisions(old, x)
        x["questions"] *= 12
        x["paths"] *= -1
        other = audit.decisions(old, x)
        np.testing.assert_array_equal(z["slope"], other["slope"])
        old["requested"][0, 1, 1, 1] = np.nan
        with self.assertRaises(ValueError):
            audit.decisions(old, x)


if __name__ == "__main__":
    unittest.main()
