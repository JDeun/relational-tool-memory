"""Test observed-prefix encoding and information retained after replacing redundancies."""

import unittest

import numpy as np
import rtm_carry_delivery_reliability_drift as study
import torch


class DriftChecks(unittest.TestCase):
    def test_same_record_only(self):
        slots = np.array([[[0, 1, 2, 1, 2, 1]]])
        x = torch.zeros((1, 1, 6, 2, 8), dtype=torch.double)
        x[..., 1, 2] = torch.tensor([0, 1, 5, 4, 3, 8])
        x[..., 1, 1] = -x[..., 1, 2]
        valid = torch.from_numpy(slots != 0)
        batch = x, x[..., 1, :3], x[..., 1, 0], valid
        out = study.encode(batch, slots)[0]
        self.assertEqual(out[..., 0, 2].flatten().tolist(), [0, 0, 0, 3, -2, 7])
        torch.testing.assert_close(out[..., 0, 2], -out[..., 0, 5])
        self.assertTrue(torch.equal(study.erase(out), x))
        for n in range(1, 7):
            prefix = tuple(b[:, :, :n] for b in batch)
            self.assertTrue(
                torch.equal(study.encode(prefix, slots[:, :, :n])[0], out[:, :, :n])
            )

    def test_reconstruct_both_sets(self):
        train, held, *_ = study.model.inputs()
        with np.load(study.model.source.PATH, allow_pickle=False) as f:
            for tag, batch in (("", train), ("test_", held)):
                x = study.encode(batch, f[tag + "slot"])[0]
                self.assertTrue(x[..., 0, 2].any() and x[..., 0, 5].any())
                x[..., 0, 5] = x[..., 0, 4] - x[..., 0, 3]
                x[..., 0, 2] = x[..., 0, 3] + x[..., 0, 1] * x[..., 0, 5]
                torch.testing.assert_close(x, batch[0], rtol=0, atol=1e-14)
