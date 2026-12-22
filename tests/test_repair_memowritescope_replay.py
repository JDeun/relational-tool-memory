"""Analytical family exclusions and score boundaries for pre-write gating."""

import unittest

import numpy as np
from rtm_repair_memowritescope_policy import pack
from rtm_repair_memowritescope_replay import replay


def _fixture():
    rng = np.random.default_rng(57)
    group = rng.permutation(128) % 16
    train = np.eye(16)[np.repeat(group, 8)]
    test = np.ones((1024, 16), np.float32)
    general = -np.ones((120, 16))
    return train, test, general, group


class WriteScopeReplayTest(unittest.TestCase):
    def test_different_decoder_widths(self):
        train, test, general, group = _fixture()
        first = replay(train, test, general, group)
        wider = [np.pad(x, ((0, 0), (0, 1))) for x in (train, test, general)]
        second = replay(*wider, group)
        merged = pack([first, second])
        np.testing.assert_array_equal(merged["center_qwen"], first["center"])
        np.testing.assert_array_equal(merged["center_gemma"], second["center"])
        np.testing.assert_array_equal(merged["allow"][0], merged["allow"][1])

    def test_family_exclusion_and_analytic_center(self):
        train, test, general, group = _fixture()
        train = np.column_stack((np.ones(1024), train))
        # Every vector has a common direction and a family-specific component.
        # Magnitude must affect neither the learned center nor any cosine.
        train *= np.geomspace(1e-200, 1e200, 1024)[:, None]
        test = np.column_stack((np.ones(1024), 0 * test))
        general = np.column_stack((-np.ones(120), 0 * general))
        result = replay(train, test, general, group)
        shapes = {
            "center": (17,),
            "loo": (1024,),
            "threshold": (),
            "cosine": (1144,),
            "allow": (1144,),
        }
        self.assertEqual(set(result), set(shapes))
        for key, shape in shapes.items():
            self.assertEqual(result[key].shape, shape)
            self.assertEqual(
                result[key].dtype, np.bool_ if key == "allow" else np.float64
            )
        full = np.r_[1.0, np.full(16, 1 / 16)]
        np.testing.assert_allclose(result["center"], full / np.linalg.norm(full))
        np.testing.assert_allclose(result["loo"], np.sqrt(15 / 32))
        np.testing.assert_allclose(result["threshold"], np.sqrt(15 / 32))
        np.testing.assert_allclose(result["cosine"][:1024], 4 / np.sqrt(17))
        np.testing.assert_allclose(result["cosine"][1024:], -4 / np.sqrt(17))
        np.testing.assert_array_equal(result["allow"], np.arange(1144) < 1024)

    def test_boundary_and_held_out_inputs_do_not_change_fit(self):
        train, test, general, group = _fixture()
        before = replay(train, test, general, group)
        self.assertEqual(before["threshold"].item(), 0)
        # The training center is (1/4,...,1/4). Start perpendicular to it.
        general.fill(0)
        general[:, :2] = [1, -1]
        general[1, 2] = -4 * np.sqrt(2) * 0.5e-12
        general[2, 2] = -4 * np.sqrt(2) * 1.5e-12
        test[27] *= -1
        after = replay(train, test, general, group)
        for name in ("center", "threshold", "loo"):
            np.testing.assert_array_equal(before[name], after[name])
        self.assertFalse(after["allow"][27])
        np.testing.assert_array_equal(after["allow"][1024:1027], [True, True, False])

    def test_threshold_is_minimum_over_states_not_family_means(self):
        train, test, general, group = _fixture()
        # Exactly one row points against the center of all other families.
        other = np.ones(16)
        other[group[19]] = 0
        train[19 * 8 + 7] = -other
        result = replay(train, test, general, group)
        self.assertEqual(result["loo"].argmin(), 19 * 8 + 7)
        self.assertAlmostEqual(result["threshold"].item(), -1)
        np.testing.assert_array_equal(result["allow"], True)

    def test_reject_degenerate_full_and_fold_centers(self):
        train, test, general, group = _fixture()
        family = np.repeat(group, 8)
        train[:] = np.where(family[:, None] < 8, 1, -1)
        with self.assertRaisesRegex(ValueError, "degenerate"):
            replay(train, test, general, group)
        # Full mean is nonzero, but omitting any all-positive family leaves
        # seven positive families, seven negative ones and a balanced family.
        train[np.flatnonzero(family == 15)[:32]] = 1
        with self.assertRaisesRegex(ValueError, "degenerate"):
            replay(train, test, general, group)

    def test_reject_bad_rows_and_group(self):
        for index in range(3):
            for value in (0, np.inf, np.nan):
                args = _fixture()
                args[index][0] = value
                with (
                    self.subTest(index=index, value=value),
                    self.assertRaises(ValueError),
                ):
                    replay(*args)
        train, test, general, group = _fixture()
        for bad in (group[:-1], group.astype(float), group % 15):
            with self.assertRaises(ValueError):
                replay(train, test, general, bad)
        with self.assertRaises(ValueError):
            replay(train, test[:, :-1], general, group)
