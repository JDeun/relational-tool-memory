"""Synthetic checks for record-level rechecking and paired inference."""

import unittest

import numpy as np
import rtm_repair_memorepeat_policy as policy
import rtm_repair_memorepeat_score as score
import rtm_repair_memorepeat_verify as verify


def fixture():
    # Direct features carry no preference. Q needs the past for one task
    # from every style and the check for the other. G always needs the past.
    phi = np.ones((32, 3, 2, 1))
    margin = np.zeros((2, 32, 2, 2, 2, 2, 2, 16))
    for model, i, w in np.ndindex(2, 32, 2):
        first = i < 16 or model == 1
        sign = 1 - 2 * w
        row = margin[model, i, ..., w, :]
        row[..., 0] = sign
        row[..., 10] = -sign if first else sign
        row[..., 13] = -row[..., 10]
        row[..., 14] = -sign
        row[..., 15] = (3 if first else 1) * sign
        row[..., 11] = (1 if first else 3) * sign
    return {"testPhi": phi, "runs": np.full((32, 3, 3), "synthetic")}, {
        "margin": margin,
        "paths": np.sign(margin).astype(np.int8),
    }


class MemoRepeatVerify(unittest.TestCase):
    def test_asymmetric_synthetic_readings(self):
        d, x = fixture()
        rng = np.random.default_rng(7532)
        phi = rng.normal(size=(32, 3, 2, 7))
        d["testPhi"] = phi / np.linalg.norm(phi, axis=-1, keepdims=True)
        values = rng.integers(-3, 4, size=x["margin"].shape).astype(float)
        values[..., 14] = values[..., ::-1, 0]
        values[..., 10] = values[..., ::-1, 13]
        x = {"margin": values, "paths": np.sign(values).astype(np.int8)}
        z = policy.policy(d, x, d["runs"][:, :2])
        verify.verify(d, x, z, score.evaluate(z))

    def test_repair_and_integer_masses(self):
        d, x = fixture()
        z = policy.policy(d, x, d["runs"][:, :2])
        y = verify.rebuild(z)
        verify.verify(d, x, z, y)
        np.testing.assert_array_equal(y["valid"], [True, False, False])
        np.testing.assert_array_equal(y["adjusted"], 4 / 65536)
        np.testing.assert_array_equal(y["passed"], True)
        for i, (past, check) in enumerate(
            ((0.05, 0.35), (0.1, 0.25), (0.2, 0.2), (0.25, 0.1), (0.35, 0.05))
        ):
            base = 1 - (past + check) / 2
            scores = y["expected"][0, :, i]
            np.testing.assert_allclose(
                scores[0],
                [
                    1,
                    (1 + base) / 2,
                    1 - check / 2,
                    1 - past / 2,
                    base,
                    (1 + base) / 2,
                    base,
                ],
            )
            np.testing.assert_allclose(scores[:, 0], [1, 0.9, (0.9 + base) / 2])
            np.testing.assert_allclose(scores[2], (scores[1] + base) / 2)
            np.testing.assert_allclose(y["expected"][1, :, i, 6], 1 - past)
        np.testing.assert_array_equal(y["expected"][2], 0.5)
        with self.assertRaises(AssertionError):
            verify.verify(d, x, z, dict(y, passed=~y["passed"]))

    def test_ties_and_one_call_choices(self):
        d, x = fixture()
        x["margin"][0, 0, ..., 15] *= (1 + 5e-13) / 3
        x["margin"][0, 1, ..., 15] *= (1 + 2e-12) / 3
        d["testPhi"][:, 2, 1] = 0.0
        d["testPhi"][:, 1, 0] = 2.0
        z = verify.decisions(d, x)
        np.testing.assert_array_equal(
            z["pick"][0, 0, 0, 0, 0], [0.5, 0.5, 1, 0, 0.5, 0]
        )
        np.testing.assert_array_equal(z["pick"][0, 1, 0, 0, 1], [1, 0.5, 1, 0, 0, 0.5])
        np.testing.assert_array_equal(z["votes"][0, 0, 0, 0, 1], [1, 1, -1])
        np.testing.assert_array_equal(z["votes"][0, 16, 0, 0, 1], [-1, 1, -1])
        np.testing.assert_array_equal(z["votes"][2, 0, 0, 0, 1], [1, 1, 1])

    def test_paired_style_and_language_rule(self):
        perfect = np.zeros((3, 32, 8), np.int64)
        perfect[0, :, :4] = 1
        perfect[1, :16] = 1
        perfect[1, 16:] = -1
        adjusted, passed = verify._test(perfect, 256)
        np.testing.assert_array_equal(adjusted, [4 / 65536, 1])
        self.assertFalse(passed.any())

    def test_reject_inconsistent_worlds(self):
        d, x = fixture()
        x["margin"][0, 0, 0, 0, 0, 0, 1, 14] = -1
        with self.assertRaises(ValueError):
            verify.decisions(d, x)
        x["paths"] = np.sign(x["margin"]).astype(np.int8)
        with self.assertRaises(ValueError):
            verify.decisions(d, x)
