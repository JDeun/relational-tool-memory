"""Synthetic checks of independent intent scoring and falsified summaries."""

import unittest

import numpy as np
from rtm_repair_memointentpair_check import check
from rtm_repair_memointentpair_metrics import metrics
from test_repair_memopairwrite_check import fixture as receipt_fixture


def fixture():
    previous, keys, match, _ = receipt_fixture()
    target = previous[0, 0, ..., 0]
    amount = np.broadcast_to(13 - target[..., None], (2, 2, 32, 4, 2, 2, 26)).copy()
    amount[..., 0] = amount[..., 8] = target
    amount[:, 0, ..., 2] = target
    amount[:, 1, :16, ..., 2] = target[:16]
    amount[:, :, ::2, ..., 4] = target[::2]
    amount[:, :, 1::2, ..., 25] = target[1::2]
    # Incorrect bindings on odd groups affect quantity only for states 1/2.
    selected = np.broadcast_to(match[512:], (2, 1024)).copy()
    selected.reshape(2, 2, 32, 16)[:, :, 1::2] ^= 1
    amount[..., 23] = target
    amount[:, :, 1::2, ..., 23] = target[1::2, ..., ::-1]
    amount[..., 7] = np.where(
        selected.reshape(amount.shape[:-1]) == 0, 13 - target, target
    )
    return (
        amount,
        keys,
        match,
        selected,
        np.ones(2, bool),
        np.ones(2, bool),
        target[:, :, 0, :],
    )


def grade(inputs):
    amount, keys, match, selected, restored, general, target = inputs
    return metrics(amount, target, keys, match, selected, restored, general)


class TestIntentCheck(unittest.TestCase):
    def test_teacher_gates_and_stratified_resampling(self):
        inputs = fixture()
        score = grade(inputs)
        z = check(*inputs[:-1], score)
        self.assertEqual(
            set(z), {"counts", "delta", "interval", "teacherCounts", "gateRates"}
        )
        np.testing.assert_array_equal(z["counts"][..., 0], 32)
        np.testing.assert_array_equal(z["teacherCounts"], 16)
        np.testing.assert_array_equal(z["gateRates"], 1.0)
        np.testing.assert_array_equal(score["agreement"], 0.75)
        np.testing.assert_array_equal(score["errors"], np.tile([0, 0, 128], (2, 2, 1)))
        np.testing.assert_array_equal(score["internal"], True)
        np.testing.assert_array_equal(z["delta"], [[0.5, 1, 0.5, 0.5]] * 2)
        draws = np.random.default_rng(814302).integers(16, size=(4096, 2, 16))
        odd = (draws % 2).mean(axis=(1, 2))
        expected = np.quantile(np.minimum(odd, 1 - odd), (0.025, 0.975))
        np.testing.assert_array_equal(z["interval"][:, 3], np.stack([expected] * 2))

    def test_change_and_preservation_are_separate(self):
        inputs = fixture()
        amount, _, _, selected = inputs[:4]
        rows = amount.reshape(2, 1024, 26)
        for model in (0, 1):
            idx = np.flatnonzero(selected[model] == model)[:26]
            rows[model, idx, 7] = 13 - rows[model, idx, 7]
        score = grade(inputs)
        z = check(*inputs[:-1], score)
        np.testing.assert_array_equal(z["gateRates"], 1 - np.eye(2) * 26 / 512)
        np.testing.assert_array_equal(score["improved"], False)

    def test_decisions_and_preservation_checks(self):
        inputs = fixture()
        score = grade(inputs)
        inputs[4][0] = False
        inputs[5][1] = False
        with self.assertRaises(AssertionError):
            check(*inputs[:-1], score)
        updated = grade(inputs)
        check(*inputs[:-1], updated)
        np.testing.assert_array_equal(updated["internal"], False)
        inputs[0][0, 1, 0, 1, 0, 0, 23] = 13 - inputs[0][0, 1, 0, 1, 0, 0, 23]
        with self.assertRaises(AssertionError):
            check(*inputs[:-1], updated)

    def test_falsified_fields(self):
        inputs = fixture()
        score = grade(inputs)
        for key, value in score.items():
            altered = value.copy()
            altered.flat[0] = 0 if altered.flat[0] else 1
            with self.subTest(key=key), self.assertRaises(AssertionError):
                check(*inputs[:-1], {**score, key: altered})

    def test_invalid_observations(self):
        inputs = fixture()
        score = grade(inputs)
        for index, location in ((1, (512, 4)), (2, 1027), (3, (0, 4))):
            inputs[index][location] ^= 1
            with self.subTest(field=index), self.assertRaises(AssertionError):
                check(*inputs[:-1], score)
            inputs[index][location] ^= 1
