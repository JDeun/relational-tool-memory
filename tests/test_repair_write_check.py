"""Synthetic tests of shared prefix purchases and k-dependent suffix actions."""

import unittest
from math import comb

import numpy as np
from rtm_repair_write_check import verify


def fixture():
    initial = np.array([True, True, False, False])
    # Unequal mass and conditional flip rates make an axis swap detectable.
    weight = np.array(
        [
            [[0, 1], [11, 0]],
            [[7, 6], [24, 1]],
            [[17, 3], [2, 4]],
            [[26, 1], [6, 1]],
        ],
        dtype=float,
    )
    weight /= weight.sum()
    plans = np.zeros((4, 4, 13), dtype=np.uint8)
    row, k = np.indices((4, 13))
    plans[0] = (row + k) % 3
    plans[1] = np.where(k == 6, 2, initial[:, None] ^ (k < 6))
    plans[2] = initial[:, None]
    plans[3] = [2] * 13
    return initial, weight, plans


def direct(initial, weight, plans):
    result = np.zeros((2, 4, 3))
    for world in (0, 1):
        events = [
            (i, fault ^ world, fault ^ world ^ flip, weight[i, fault, flip])
            for i, fault, flip in np.ndindex(weight.shape)
        ]
        agree = sum(mass for i, _, report, mass in events if report == initial[i])
        for k in range(13):
            chance = comb(12, k) * agree**k * (1 - agree) ** (12 - k)
            for arm in range(4):
                for i, truth, report, mass in events:
                    action = int(plans[arm, i, k])
                    final = report if action == 2 else action
                    failed = 12 * (report != truth) + 52 * (final != truth)
                    bought = 12 + 52 * (action == 2)
                    result[world, arm] += (
                        chance
                        * mass
                        * np.array([failed, bought, failed + bought / 25])
                        / 64
                    )
    return result


class RepairWriteCheckTest(unittest.TestCase):
    def test_all_rows_and_actions_share_one_prefix(self):
        args = fixture()
        expected = direct(*args)
        self.assertLess(verify(*args, expected), 1e-11)
        np.testing.assert_allclose(expected[:, 3, 1], 1)
        np.testing.assert_allclose(expected[:, 2, 1], 12 / 64)
        changed = ~args[0]
        with self.assertRaises(ValueError):
            verify(changed, *args[1:], expected)

    def test_endpoints_and_fixed_verifier_axis(self):
        initial = np.array([True])
        # Initially always wrong, verifier always flips and agrees.
        weight = np.zeros((1, 2, 2))
        weight[0, 0, 1] = 1
        plans = np.full((4, 1, 13), 2, dtype=np.uint8)
        plans[:, 0, 12] = 0
        plans[:, 0, 0] = 1
        values = np.tile([12 / 64, 12 / 64, 12 * 1.04 / 64], (2, 4, 1))
        self.assertLess(verify(initial, weight, plans, values), 1e-12)

    def test_each_metric_checked(self):
        args = fixture()
        expected = direct(*args)
        for index in np.ndindex(expected.shape):
            wrong = expected.copy()
            wrong[index] += 1e-9
            with (
                self.subTest(index=index),
                self.assertRaisesRegex(ValueError, "metrics"),
            ):
                verify(*args, wrong)

    def test_bad_contract(self):
        initial, weight, plans = fixture()
        values = direct(initial, weight, plans)
        for args in (
            (initial.astype(int), weight, plans, values),
            (initial, weight / 2, plans, values),
            (initial, weight[:, 0], plans, values),
            (initial, weight, plans[..., :12], values),
            (initial, weight, plans.astype(float), values),
            (initial, weight, np.full_like(plans, 3), values),
            (initial, weight, plans, np.full_like(values, np.nan)),
            (initial, weight, plans, values[0]),
        ):
            with self.assertRaises(ValueError):
                verify(*args)
