"""Check phase and delivery recurrences, replay and evidence censoring."""

import unittest

import numpy as np
import rtm_carry_online_audit as audit
import rtm_carry_online_filter as online
import torch


class OnlineTrust(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(2078)
        rows = []
        for j in range(64):
            obs, base = torch.from_numpy(rng.random((2, 3, 16)) / 20)
            rows.append((obs, base, 1 + j % 3, 0))
        self.args = (
            np.array([0.3, 0.1, 0.6]),
            np.array([0.7, 0.2, 0.1]),
            rows,
            np.arange(0, 64, 8),
            np.full((63, 2), 0.03),
        )
        self.slots = np.arange(8) % 3
        self.received = audit.mix.MASKS[83].copy()

    def test_stationary(self):
        np.testing.assert_allclose(online.advance(online.START), online.START)
        mass = np.broadcast_to(online.START, (256, 5)).copy()
        for j in range(8):
            if j:
                mass = mass @ online.TRANSITION
            mass *= online.ERROR == audit.mix.MASKS[:, j, None]
        np.testing.assert_allclose(
            mass.sum(1), audit.mix.priors()[-1], rtol=0, atol=1e-15
        )

    def test_both_originals_and_withdrawal(self):
        values = audit.tree.tree(self.args, self.slots)
        original, _ = online.filter_path(self.args, self.slots, self.received)
        for j in (0, 3, 7):
            joint = []
            for bit in (0, 1):
                check = (j, bit)
                result, _ = online.filter_path(
                    self.args, self.slots, self.received, check
                )
                truth = audit.reference(values, self.args[3], self.received, check)
                np.testing.assert_allclose(result, truth, rtol=0, atol=1e-12)
                np.testing.assert_array_equal(result[:, : 8 * j], original[:, : 8 * j])
                joint.append(result[:, 8 * j :])
            logs, p = np.stack(joint, axis=1)
            mix = np.logaddexp(*logs)
            np.testing.assert_allclose(mix, original[0, 8 * j :], rtol=0, atol=1e-12)
            np.testing.assert_allclose(
                (p * np.exp(logs - mix)).sum(0),
                original[1, 8 * j :],
                rtol=0,
                atol=1e-12,
            )
        restored, _ = online.filter_path(self.args, self.slots, self.received)
        np.testing.assert_array_equal(original, restored)

    def test_invalid(self):
        for check in [(8, 1), (-1, 1), (2, 2)]:
            with self.assertRaises(ValueError):
                online.filter_path(self.args, self.slots, self.received, check)
        self.received[2] = -1
        with self.assertRaises(ValueError):
            online.filter_path(self.args, self.slots, self.received)
