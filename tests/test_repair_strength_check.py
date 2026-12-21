import unittest

import numpy as np
from rtm_repair_strength_check import verify


def synthetic():
    rng = np.random.default_rng(688801)
    coef = np.zeros(1536)
    coef[:2] = [3.0, -4.0]
    gradient = np.zeros((96, 2, 2, 1536), np.float32)
    gradient[..., :2] = rng.standard_normal((96, 2, 2, 2))
    clean = rng.standard_normal((96, 2, 2, 2))
    signed = rng.standard_normal((96, 2, 2, 3, 2, 2)).astype(np.float32)
    # A tie for every zero threshold and a development-only shift.
    signed[48] = 0
    signed[49:, 0, 0, :, 0, 0] += 1
    derivative = gradient.astype(float) @ (coef / 5)
    levels = np.array([0.0005, 0.01, 0.2])
    margin = signed.astype(float)[..., 0] - signed[..., 1]
    slope = np.moveaxis((margin[..., 0] - margin[..., 1]) / (2 * levels), -1, 0)

    def cross(x):
        return (x[..., 0, 0] + x[..., 1, 1] - x[..., 0, 1] - x[..., 1, 0]) / 4

    offset = cross(derivative[:48]).mean() * 2
    value = cross(slope) * 2
    centers = np.column_stack((np.full(3, offset), value[:, :48].mean(1), np.zeros(3)))
    score = value[:, None, 48:] - centers[:, :, None]
    pairs = rng.permutation(48).reshape(6, 2, 2, 2)
    label = np.zeros(48)
    label[pairs] = [1, -1]
    hit = np.where(abs(score) <= 1e-12, 0.5, score * label > 0)
    return (
        {
            "coef": coef,
            "scale": np.asarray(2.5),
            "offset": offset,
            "gradient": gradient,
            "base": clean,
            "signed": np.stack([signed[48:, :, :, 2], signed[48:, :, :, 0]], axis=3),
        },
        {
            "signed": signed,
            "directions": np.stack(
                [np.outer(levels, coef / 5), -np.outer(levels, coef / 5)], axis=1
            ).astype(np.float32),
            "ordinaryError": np.zeros(6),
            "ordinaryFirst": np.arange(6),
            "ordinaryLast": np.arange(6),
        },
        {
            "derivative": derivative,
            "slope": slope,
            "center": centers,
            "score": score,
            "off": cross(clean[48:, ..., 0] - clean[48:, ..., 1]),
            "tangent": cross(derivative[48:]) * 2 - offset,
        },
        {"pairs": pairs, "rate": hit.mean(-1), "hit": hit},
    )


class StrengthCheckTest(unittest.TestCase):
    def test_independent_reconstruction(self):
        result = verify(*synthetic())
        self.assertEqual(result["checked"], 432)
        self.assertLess(result["scoreError"].max(), 1e-9)
        np.testing.assert_array_equal(result["choice"][:, 2, 0], 0)

    def test_changed_policy(self):
        for key in ("score", "derivative", "slope", "center", "off", "tangent"):
            with self.subTest(key=key):
                data = synthetic()
                data[2][key].flat[0] += 2e-9
                with self.assertRaisesRegex(ValueError, key):
                    verify(*data)

    def test_choice_change_within_tolerance(self):
        data = synthetic()
        data[2]["score"][0, 2, 0] = 2e-12
        with self.assertRaisesRegex(ValueError, "Choice changed"):
            verify(*data)

    def test_changed_grade(self):
        for key in ("pairs", "hit", "rate"):
            with self.subTest(key=key):
                data = synthetic()
                data[3][key].flat[0] = 49
                with self.assertRaisesRegex(ValueError, key):
                    verify(*data)

    def test_replay_and_bypass_checks(self):
        for i, key in (
            (0, "signed"),
            (1, "ordinaryLast"),
            (1, "ordinaryError"),
            (0, "gradient"),
            (1, "directions"),
        ):
            with self.subTest(key=key):
                data = synthetic()
                data[i][key].flat[0] += 1
                with self.assertRaises(ValueError):
                    verify(*data)

    def test_reject_nonfinite(self):
        data = synthetic()
        data[2]["score"][2, 2, 1] = np.nan
        with self.assertRaisesRegex(ValueError, "score"):
            verify(*data)
