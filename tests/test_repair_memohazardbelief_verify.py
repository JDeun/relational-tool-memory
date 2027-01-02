"""R7770. Synthetic full-state oracle with explicit true report polarity."""

import unittest
from fractions import Fraction

import numpy as np
import rtm_repair_memohazardbelief_verify as v


def _transition(method):
    limit = (128, 6, 288)[method]
    scores = np.arange(-limit, limit + 1)
    threshold = 77 if method == 0 else 3
    follow = np.where(
        scores >= threshold, 1.0, np.where(scores <= -threshold, 0.0, 0.5)
    )
    next_id = np.zeros((2, 2, len(scores)), int)
    for side, changed, k in np.ndindex(next_id.shape):
        if method == 0:
            old = Fraction(k, 256)
            a, b = (
                (Fraction(4, 10), Fraction(1, 10))
                if side == 0
                else (Fraction(1, 10), Fraction(4, 10))
            )
            if not changed:
                a, b = 1 - a, 1 - b
            posterior = old * a / (old * a + (1 - old) * b)
            next_id[side, changed, k] = round(
                256 * ((1 - posterior) / 32 + posterior * 31 / 32)
            )
        else:
            increment = (3 if changed else -1) * (1 if side == 0 else -1)
            next_id[side, changed, k] = min(2 * limit, max(0, k + increment))
    return follow, next_id


def _oracle():
    mix = np.zeros((4, 5, 3, 96, 3))
    for m in range(3):
        follow, transitions = _transition(m)
        n = len(follow)
        for i, (lo, hi) in enumerate(
            ((0.225, 0.275), (0.175, 0.325), (0.125, 0.375), (0.075, 0.425))
        ):
            for j, h in enumerate((0.0, 0.01, 0.03, 0.06, 0.12)):
                mass = np.zeros((2, n))
                mass[:, n // 2] = 0.5
                for t in range(96):
                    after = np.zeros_like(mass)
                    for wrong in range(2):
                        for code in range(3):
                            label = 2 - code if wrong else code
                            mix[i, j, m, t, label] += mass[
                                wrong, follow == (1 - code / 2)
                            ].sum()
                        for side, chosen in enumerate((follow, 1 - follow)):
                            risk = hi if wrong == side else lo
                            for change, weight in enumerate((1 - risk, risk)):
                                after[wrong] += np.bincount(
                                    transitions[side, change],
                                    weights=mass[wrong] * chosen * weight,
                                    minlength=n,
                                )
                    mass = np.array([[1 - h, h], [h, 1 - h]]) @ after
    return mix


def _family_means(y, mix):
    out = np.empty((4, 5, 2, 16, 3, 6))
    for i, j in np.ndindex(4, 5):
        rows = y["riskgroups"][:, i : i + 2]
        high, low = rows[..., 2].mean(axis=1)
        margin = rows[..., 1].mean(axis=(0, 1))
        for m in range(3):
            out[i, j, ..., m] = (
                sum((high * a + margin * b + low * c for a, b, c in mix[i, j, m])) / 96
            )
        out[i, j, ..., 3] = margin
        out[i, j, ..., 4] = (high + low) / 2
        out[i, j, ..., 5] = high
    return out


class TestHazardBeliefVerify(unittest.TestCase):
    def test_joint_direction_oracle_and_group_replay(self):
        y = {"riskgroups": np.random.default_rng(7770).random((2, 5, 2, 16, 3, 5))}
        y["riskgroups"][1, ..., 1] = y["riskgroups"][0, ..., 1]
        mix = _oracle()
        groups = _family_means(y, mix)
        result = v.verify(y, {"mix": mix}, {"groups": groups})
        np.testing.assert_allclose(result["mix"], mix, atol=1e-13, rtol=0)
        np.testing.assert_allclose(result["groups"], groups, atol=1e-13, rtol=0)

    def test_integer_rounding_and_decision_thresholds(self):
        np.testing.assert_array_equal(
            v._round_even(np.arange(1, 10, 2), 2), [0, 2, 2, 4, 4]
        )
        action, dest = v._kernel(0)
        np.testing.assert_array_equal(action[[51, 52, 204, 205]], [2, 1, 1, 0])
        np.testing.assert_array_equal(dest[:, 128], [200, 104, 56, 152])
        np.testing.assert_array_equal(dest, 256 - dest[[2, 3, 0, 1], ::-1])

    def test_precheck_and_reversal_timing(self):
        mix = v._mix()
        np.testing.assert_array_equal(mix[:, :, :, 0, 1], 1.0)
        np.testing.assert_allclose(mix[:, :, 0, 1, 1], 1.0, rtol=0, atol=1e-15)
        np.testing.assert_allclose(mix[3, 0, 1, 1], [0.2125, 0.75, 0.0375])
        np.testing.assert_allclose(mix[3, 4, 1, 1], [0.1915, 0.75, 0.0585])
        np.testing.assert_allclose(
            mix[:, :, 1, :3], mix[:, :, 2, :3], atol=1e-15, rtol=0
        )
        self.assertTrue(np.any(abs(mix[:, :, 1, 20] - mix[:, :, 2, 20]) > 0.001))

    def test_unused_arms_and_corrupt_records(self):
        r = np.zeros((2, 5, 2, 16, 3, 5))
        r[0, ..., 2] = 1
        r[..., 1] = 0.375
        mix = v._mix()
        groups = v._groups(r, mix)
        np.testing.assert_array_equal(groups[..., 3], 0.375)
        np.testing.assert_array_equal(groups[..., 4], 0.5)
        np.testing.assert_array_equal(groups[..., 5], 1.0)
        r[..., [0, 3, 4]] = 0.625
        np.testing.assert_array_equal(v._groups(r, mix), groups)
        with self.assertRaises(AssertionError):
            v.verify({"riskgroups": r}, {"mix": mix + 0.001}, {"groups": groups})
        with self.assertRaises(AssertionError):
            v.verify({"riskgroups": r}, {"mix": mix}, {"groups": groups + 0.001})
        r[0, 2, 0, 6, 0, 1] = np.nan
        with self.assertRaises(ValueError):
            v._groups(r, mix)
