"""Synthetic checks of family exclusion and independent pre-write routing."""

import unittest

import numpy as np
from rtm_repair_memowritescope_gate import gate


def fixture():
    rng = np.random.default_rng(913)
    group = rng.permutation(128) % 16
    rows = rng.normal(size=(2168, 12)).astype(np.float32)
    rows[:1024, 0] += 1
    return rows[:1024], rows[1024:2048], rows[2048:], group


class TestWriteGate(unittest.TestCase):
    def test_direct_leave_family_out(self):
        train, test, general, group = fixture()
        out = gate(train, test, general, group)
        self.assertEqual(set(out), {"center", "loo", "threshold", "cosine", "allow"})
        for field, shape in (
            ("center", (12,)),
            ("loo", (1024,)),
            ("threshold", ()),
            ("cosine", (1144,)),
            ("allow", (1144,)),
        ):
            self.assertEqual(out[field].shape, shape)
            self.assertEqual(
                out[field].dtype, np.bool_ if field == "allow" else np.float64
            )
        x = np.vstack((train, test, general)).astype(float)
        x /= np.linalg.norm(x, axis=1, keepdims=True)
        center = x[:1024].mean(0)
        center /= np.linalg.norm(center)
        ids = np.repeat(group, 8)
        loo = np.empty(1024)
        for family in range(16):
            mean = x[:1024][ids != family].mean(0)
            loo[ids == family] = x[:1024][ids == family] @ mean / np.linalg.norm(mean)
        cosine = x[1024:] @ center
        np.testing.assert_allclose(out["center"], center, rtol=0, atol=1e-14)
        np.testing.assert_allclose(out["loo"], loo, rtol=0, atol=1e-14)
        np.testing.assert_allclose(out["cosine"], cosine, rtol=0, atol=1e-14)
        self.assertAlmostEqual(float(out["threshold"]), loo.min(), places=14)
        np.testing.assert_array_equal(out["allow"], cosine >= loo.min() - 1e-12)

    def test_independence_and_scaling(self):
        args = [x.astype(float) for x in fixture()[:3]]
        group = fixture()[3]
        initial = gate(*args, group)
        scaled = gate(args[0] * 1e300, args[1] * 1e-300, args[2], group)
        for key in initial:
            np.testing.assert_allclose(scaled[key], initial[key], rtol=0, atol=1e-14)
        args[1][19] *= -1
        args[2] *= -1
        changed = gate(*args, group)
        for key in ("center", "loo", "threshold"):
            np.testing.assert_array_equal(initial[key], changed[key])
        wanted = initial["cosine"].copy()
        wanted[19] *= -1
        wanted[1024:] *= -1
        np.testing.assert_array_equal(changed["cosine"], wanted)

    def test_inclusive_boundary(self):
        train = np.tile([1.0, 0.0], (1024, 1))
        test = train.copy()
        test[0, 1] = 1e-6
        test[1, 1] = 2e-6
        general = -train[:120]
        out = gate(train, test, general, np.arange(128) % 16)
        self.assertEqual(out["threshold"], 1)
        np.testing.assert_array_equal(out["allow"][:3], [True, False, True])
        self.assertFalse(out["allow"][1024:].any())

    def test_reject_degenerate_centers(self):
        train = np.tile([1.0, 0.0], (1024, 1))
        train[1::2] *= -1
        group = np.repeat(np.arange(16), 8)
        with self.assertRaises(ValueError):
            gate(train, train, train[:120], group)
        train[:64] = [1, 0]
        # Removing the first family now gives a zero mean despite a nonzero full mean.
        with self.assertRaises(ValueError):
            gate(train, train, train[:120], group)

    def test_reject_invalid_inputs(self):
        for i in range(3):
            for value in (0, np.inf, np.nan):
                args = list(fixture())
                args[i][0] = value
                with self.subTest(arg=i, value=value), self.assertRaises(ValueError):
                    gate(*args)
        args = fixture()
        for index, invalid in (
            (0, args[0].astype(int)),
            (0, args[0][0]),
            (1, args[1][:, :10]),
            (2, args[2][:119]),
            (3, args[3].astype(float)),
            (3, args[3] + 1),
            (3, np.zeros(128, int)),
        ):
            bad = list(args)
            bad[index] = invalid
            with self.assertRaises(ValueError):
                gate(*bad)
