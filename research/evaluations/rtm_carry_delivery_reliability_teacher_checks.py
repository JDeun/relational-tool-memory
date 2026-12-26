"""Check teacher masks, labels and denominators independently."""

import unittest

import numpy as np
import rtm_carry_delivery_reliability_teacher_trial as study
import torch


class TeacherChecks(unittest.TestCase):
    def test_all_bits(self):
        paths = np.arange(256)[None, :]
        slots = np.broadcast_to(np.arange(9, dtype=np.uint8), (1, 256, 9))
        expected = [[0] + [int(c) for c in f"{i:08b}"[::-1]] for i in range(256)]
        np.testing.assert_array_equal(study.teacher.status(slots, paths)[0], expected)
        with self.assertRaises(AssertionError):
            study.teacher.status(slots + 1, paths)

    def test_target_loss(self):
        batch = study.model.inputs()[0]
        target = study.teacher.targets(batch)
        _, state, keep, valid = batch
        z, a, b = state.unbind(-1)
        self.assertTrue(torch.all((target == a) | (target == b)))
        self.assertTrue(torch.equal(target[~valid], keep[~valid]))
        with np.load(study.source.PATH, allow_pickle=False) as f:
            slot = f["slot"].astype(int)
        paths = study.source.data.sample(128, 199601).astype(int)
        error = torch.from_numpy((paths[..., None] >> np.maximum(0, slot - 1)) & 1)
        test = torch.linspace(-2, 2, keep.numel(), dtype=keep.dtype).reshape(keep.shape)
        p = study.model.apply_score(state, test, keep)
        q = torch.sigmoid(torch.logit(z) + torch.tanh(test))
        torch.testing.assert_close(
            (p - target) ** 2, (q - error) ** 2 * (b - a) ** 2, atol=5e-12, rtol=0
        )

    def test_weighted_subset(self):
        valid = np.array([[[True], [False]], [[False], [True]]])
        err = np.zeros_like(valid, dtype=float)
        p = np.array(
            [[[[0.0], [1.0]], [[1.0], [1.0]]], [[[1.0], [0.0]], [[0.0], [0.0]]]]
        )
        r = study.calibration(
            p,
            err,
            valid,
            np.array([0.8, 0.2]),
            np.array([[1, 1], [2, 0], [0, 2]]),
            ("change", "keep"),
        )
        self.assertEqual(r["weightedCount"], 1.0)
        self.assertAlmostEqual(r["methods"]["change"]["gain"], 0.6)
        np.testing.assert_allclose(r["methods"]["change"]["bounds"], [-0.92, 0.98])
        self.assertEqual(r["methods"]["keep"]["bounds"], [0.0, 0.0])
