"""Tests of the synthetic Dory response table without using evaluation worlds."""

import unittest
from unittest.mock import patch

import numpy as np
import rtm_repair_memodaydory_epoch as ep
import torch


class EpochTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.data = ep.freeze()

    def test_crossed_signs(self):
        # Each phase hashes the predictions in their original order.
        check = ep.audit(self.data)
        self.assertTrue(check["stagePredictionsRestored"])
        self.assertTrue(check["geometry"]["reproduced"])
        self.assertTrue(check["policy"]["reproduced"])
        self.assertFalse(
            np.array_equal(self.data["stageHashes"][0], self.data["stageHashes"][1])
        )

    def test_no_grading_before_seal(self):
        with patch.object(ep.io, "load") as read:
            with self.assertRaises(ValueError):
                ep.run("verify", ep.Path("no-archive"))
            read.assert_not_called()

    def test_corrupt_hash(self):
        h = self.data["stageHashes"].copy()
        h[1, 12] ^= 1
        with self.assertRaises(AssertionError):
            ep.audit({**self.data, "stageHashes": h})

    def test_both_active_or_inactive(self):
        axes = torch.eye(2, dtype=torch.float64).repeat(3, 1, 1)
        state = torch.tensor(
            [[1.0, -1.0], [-1.0, 0.0], [1.0, 1.0]], dtype=torch.float64
        )
        solution = ep.minimum(axes, state, torch.ones_like(state))
        torch.testing.assert_close(
            solution,
            torch.tensor(
                [[0.0, 1.0005], [1.0005, 0.0005], [0.0, 0.0]], dtype=torch.float64
            ),
        )
