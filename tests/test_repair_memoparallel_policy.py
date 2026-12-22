"""Synthetic checks of the R7921 profile and prediction freeze."""

import unittest
from math import comb

import numpy as np
import rtm_repair_memoparallel_policy as p


def _trace():
    logits = np.zeros((3, 64, 2, 2, 2, 2, 8, 2))
    logits[..., 0, 0] = np.array([1, 0, -1])[:, None, None, None, None, None] * [
        0.001,
        -0.001,
    ]
    live = logits[..., 0, :].copy()
    clean = live.reshape(3, 64, 2, 4, 2, 2)[:, :, :, [0, 3]].reshape(3, 512, 2)
    return {
        "logits": logits,
        "live": live,
        "restored": clean.copy(),
        "restoredCheck": clean.copy(),
        "params": np.array([2836, 2836, 2836, 2052, 2555, 2752, 2652]),
        "control": np.zeros((3, 2, 120, 4)),
        "relative": np.zeros((3, 1024)),
        "loss": np.zeros((7, 80)),
        "gate": np.full((3, 1024, 3), 1 / 3),
        "replayError": np.zeros(3),
        "trainError": np.zeros(3),
        "liveError": np.zeros(3),
        "restoreError": np.zeros(3),
        "restoreCheckError": np.zeros(3),
    }


def _data():
    trust, mass = p.src.rotate()
    train = np.zeros((1024, 3, 19))
    _, _, h, _, j = np.indices((64, 2, 2, 2, 2)).reshape(5, -1)
    train[:, 0, 0] = 1 - 2 * (h ^ j)
    test = np.zeros((64, 2, 2, 2, 2, 3, 19))
    test[..., 0, 0] = [1, -1]
    return {
        "trainKey": train,
        "trainTrust": trust,
        "trainMass": mass,
        "testKey": test,
        "runs": np.zeros((64, 3, 3), dtype=int),
    }


class TestParallelPolicy(unittest.TestCase):
    def test_profile_counts(self):
        expected = np.zeros((5, 3))
        for row, (e, f) in enumerate(p.RATES):
            for i, j in np.ndindex(13, 13):
                a = comb(12, i) * e**i * (1 - e) ** (12 - i)
                b = comb(12, j) * f**j * (1 - f) ** (12 - j)
                profile = 0 if i >= j + 2 else 2 if j >= i + 2 else 1
                expected[row, profile] += a * b
        np.testing.assert_allclose(p.mix(), expected, rtol=0, atol=1e-14)

    def test_freeze_and_four_rotation_ridge(self):
        d = _data()
        z = p.policy(d, [_trace(), _trace()])
        self.assertEqual(z["margins"].shape, (2, 3, 64, 2, 2, 2, 9))
        np.testing.assert_array_equal(z["vote"][1, :, 4, 1, 0, 0, 0], [1, 0, -1])
        # Only three columns of this design are active. Solve for those
        # coefficients directly from the weighted target masses.
        trust = d["trainTrust"].reshape(-1, 2)
        mass = d["trainMass"].reshape(-1, 2)
        feature = np.tile(d["trainKey"][:, 0, 0], 4)
        x = np.column_stack((feature, feature[:, None] * (1 - 2 * trust)))
        beta = np.linalg.solve(
            np.eye(3) + x.T @ (4 * mass.sum(1, keepdims=True) * x),
            x.T @ (4 * (mass[:, 0] - mass[:, 1])),
        )
        np.testing.assert_allclose(z["coef"][[0, 57, 114]], beta, atol=1e-11)
        np.testing.assert_allclose(
            z["margins"][0, :, 0, 0, 0, 0, 8],
            beta[0] + (1 - 2 * p.src.TRUST) @ beta[1:],
        )

    def test_restoration_votes_below_error_bound(self):
        for profile in range(3):
            for name in ("live", "restored", "restoredCheck"):
                with self.subTest(profile=profile, name=name):
                    r = _trace()
                    # A small shift can change a decision even within 0.003.
                    r[name][profile].reshape(-1, 2)[:2, 0] = (
                        [0, 0] if profile != 1 else [0.001, 0]
                    )
                    with self.assertRaises(AssertionError):
                        p.validate(r)

    def test_static_disabled_and_bounds(self):
        for method in (4, 7):
            r = _trace()
            r["logits"][2, 0, 0, 0, 0, 0, method, 0] = 0.01
            with self.assertRaises(AssertionError):
                p.validate(r)
        for key in ("relative", "trainError", "restoreCheckError"):
            r = _trace()
            r[key].flat[-1] = 0.026
            with self.assertRaises(ValueError):
                p.validate(r)
        r = _trace()
        r["params"][6] -= 1
        with self.assertRaises(AssertionError):
            p.validate(r)
