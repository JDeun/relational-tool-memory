"""R7577 synthetic tests with no access to stored observations."""

import runpy
import sys
import unittest
from itertools import product
from math import comb
from types import SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np
import rtm_repair_memoupdate_policy as policy
import rtm_repair_memoupdate_verify as verify


def fixture():
    paths = np.zeros((2, 32, 8, 2, 2, 3, 8), np.int8)
    for a, b in np.ndindex(2, 2):
        row = paths[..., a, b, :, :]
        row[:] = 1 - a - b
        row[..., 1, 0] = 1 - 2 * a
        row[..., 2, 0] = 1 - 2 * b
    mass = policy.prior_counts()
    plan, adv = policy.rule(mass)
    return {
        "paths": paths,
        "rates": policy.RATES,
        "groups": policy.groups(),
        "mass": mass,
        "plan": plan,
        "advantage": adv,
    }


def previous(p, q):
    def prob(x, i):
        return comb(4, i) * x**i * (1 - x) ** (4 - i)

    return sum(
        prob(p, i) * prob(q, j) * (1 if i < j else 0.5)
        for j in range(5)
        for i in range(j + 1)
    )


class MemoUpdateVerify(unittest.TestCase):
    def test_exact_transfer_and_policy(self):
        z = fixture()
        y = verify.rebuild(z)
        stable = 0.0
        for p, q in z["rates"]:
            first = previous(p, q)
            stable += ((1 - p) * first + (1 - q) * (1 - first)) / 5
        expected = y["expected"]
        np.testing.assert_allclose(expected[:, :, 0, 1], [[stable, 1.62 - stable]] * 2)
        np.testing.assert_allclose(expected[:, 0, 0, 2], expected[:, 1, 0, 2])
        np.testing.assert_allclose(expected[:, :, 1:], 0.81)
        np.testing.assert_allclose(expected[..., 4], 0.81)
        np.testing.assert_allclose(
            y["mixed"], 0.75 * expected[:, 0] + 0.25 * expected[:, 1]
        )
        np.testing.assert_allclose(y["conflict"], (expected - 0.645) / 0.33)
        verify.verify(z, y)
        with self.assertRaises(AssertionError):
            verify.verify(z, dict(y, mixed=expected[:, 0]))
        z["plan"][4, 0, 0, 1, 0] = 3
        with self.assertRaises(ValueError):
            verify.rebuild(z)

    def test_paired_effect_thresholds(self):
        # A large mixture advantage can coexist with a small shift advantage.
        data = np.zeros((2, 2, 32, 8, 8, 5), dtype=object)
        data[:, :, :, :, 0, 0] = verify._UNIT // 50
        data[0, 1, ..., 0, 1] = verify._UNIT // 100 + 1
        data[1, 1, ..., 0, 1] = verify._UNIT // 100
        adjusted, passed = verify._paired(data)
        np.testing.assert_array_equal(adjusted, 40 / 65536)
        np.testing.assert_array_equal(passed[0], [False] * 4 + [True] * 6)
        np.testing.assert_array_equal(passed[1], True)
        data[:, :, :, 4:, 0, 0] = 0
        data[:, :, :, :4, 0, 0] = verify._UNIT
        _, passed = verify._paired(data)
        self.assertFalse(passed.any())

    def test_style_tail_and_rotations(self):
        vals = [10**25 * i + (i % 3) for i in range(-7, 9)]
        count = sum(
            abs(sum(x * y for x, y in zip(vals, s, strict=True))) >= abs(sum(vals))
            for s in product((-1, 1), repeat=16)
        )
        self.assertEqual(verify._tail(vals), count / 65536)
        z = fixture()
        paths = z["paths"]
        paths.fill(0)
        paths[0, 4, 7, 0] = 1
        paths[0, 4, 7, 1] = -1
        y = verify.rebuild(z)
        np.testing.assert_allclose(y["expected"][0], 0.5 + 0.31 / 256)
        np.testing.assert_allclose(y["expected"][1], 0.5)
        np.testing.assert_array_equal(y["adjusted"], 1.0)
        z["groups"][31, 5] = 31
        with self.assertRaises(ValueError):
            verify.rebuild(z)

    def test_mock_cli(self):
        z = fixture()
        y = verify.rebuild(z)
        io = Mock()
        io.load.side_effect = [z, y]
        p = SimpleNamespace(
            io=io,
            REG="registered",
            DEST="plan",
            PINS={7575: "p", 7576: "s"},
            file=lambda n, l: (n, l),
        )
        modules = {
            "rtm_repair_memoupdate_policy": p,
            "rtm_repair_memoupdate_score": SimpleNamespace(DEST="score"),
        }
        with patch.dict(sys.modules, modules):
            runpy.run_path(verify.__file__, run_name="__main__")
        dest, meta, data = io.save.call_args.args
        self.assertEqual(dest, (7577, "verify"))
        self.assertEqual(meta["sources"], ["p", "s"])
        np.testing.assert_array_equal(data["passed"], y["passed"])
