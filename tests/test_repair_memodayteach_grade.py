"""Synthetic tests for accuracy, teacher diagnostics and exact gate boundaries."""

import unittest

import numpy as np
import rtm_repair_memodayrank_grade as rank
import rtm_repair_memodayteach_grade as teach
from test_repair_memodayrank_grade import _fixture


class TeachGrade(unittest.TestCase):
    def both(self, pred, pairs, perm):
        out = teach.grade(pred, pairs, perm)
        check = teach.recount(pred, pairs, perm)
        self.assertEqual(out.keys(), check.keys())
        for key, v in out.items():
            np.testing.assert_array_equal(v, check[key], strict=True, err_msg=key)
        return out

    def test_existing_rank_and_new_control_order(self):
        pred, pairs, p, target = _fixture()
        pred = np.where(
            np.random.default_rng(182).random(pred.shape) < 0.51, target, pred
        )
        old = rank.grade(pred, pairs, p, seed=862803)
        out = self.both(pred, pairs, p)
        self.assertEqual(set(out), set(old) | {"improved", "teaching", "close"})
        self.assertEqual(out["passed"].shape, (2, 2, 14))
        self.assertEqual(out["interval"].shape, (2, 2, 14, 2))
        for key in ("target", "rate", "bySeed", "byPolicy", "byLanguage"):
            np.testing.assert_array_equal(out[key], old[key])
        for key in ("delta", "interval", "passed"):
            np.testing.assert_array_equal(out[key][:, :, :9], old[key])
        rates = old["rate"]
        np.testing.assert_allclose(
            out["delta"][:, :, 9:], rates[..., :1] - rates[..., [3, 4, 15, 21, 16]]
        )

    def test_teacher_tie_and_stronger_teacher_are_not_vetoes(self):
        pred, pairs, p, target = _fixture()
        pred[:, :, 16] = target
        pred[1, :, 0] = pairs[:, 0]
        out = self.both(pred, pairs, p)
        np.testing.assert_array_equal(out["close"], [True, False])
        # One-sided selection cannot pass the paired accuracy requirement.
        np.testing.assert_array_equal(out["eligible"], [True, False])
        np.testing.assert_array_equal(out["passed"][0, :, :13], True)
        np.testing.assert_array_equal(out["passed"][:, :, -1], False)
        pred[1, :, 0] = target
        pred[1, :, 0, :, :8] = (target[:, :8] + 1) % 8
        out = self.both(pred, pairs, p)
        np.testing.assert_array_equal(out["eligible"], True)
        np.testing.assert_array_equal(out["close"], [True, False])
        np.testing.assert_array_equal(out["improved"], True)
        np.testing.assert_array_equal(out["teaching"], True)

    def test_hard_label_and_previous_reader_independent(self):
        pred, pairs, p, target = _fixture()
        pred[0, :, 1] = target
        pred[1, :, 2] = target
        out = self.both(pred, pairs, p)
        np.testing.assert_array_equal(out["eligible"], False)
        np.testing.assert_array_equal(out["improved"], [False, True])
        np.testing.assert_array_equal(out["teaching"], [True, False])

    def test_pairing_and_extra_control_interval(self):
        pred, pairs, p, target = _fixture()
        pred[:, :, 15] = pairs[:, 0]
        pred[:, :, 21][:, :, p < 128, :16] = target[p < 128, :16]
        out = self.both(pred, pairs, p)
        np.testing.assert_array_equal(out["delta"][0, :, 11], [0.5, 1])
        draws = np.random.default_rng(862803).integers(32, size=(4096, 2, 32))
        share = (draws < 16).mean(axis=-1).prod(axis=1)
        expected = np.percentile(1 - share, [2.5, 97.5])
        np.testing.assert_array_equal(out["interval"][0, 1, 12], expected)
        pred[1, :, 21] = target
        after = self.both(pred, pairs, p)
        np.testing.assert_array_equal(after["eligible"], [True, False])
        np.testing.assert_array_equal(after["passed"][1, :, :12], True)
        np.testing.assert_array_equal(after["passed"][1, :, 12], False)

    def test_strict_endpoint_and_inclusive_effect(self):
        delta = np.full((2, 2, 14), 0.02)
        lower = np.full_like(delta, 0.01)
        delta[1, 0, 0] = np.nextafter(0.02, 0)
        lower[1, 1, 1] = 0
        lower[0, 1, 13] = -0.02
        lower[1, 0, 13] = np.nextafter(-0.02, 0)
        out = teach._gates(delta, lower)
        for key in ("eligible", "improved", "teaching"):
            np.testing.assert_array_equal(out[key], [True, False])
        np.testing.assert_array_equal(out["close"], [False, True])
