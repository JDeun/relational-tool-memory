"""Guard against reading the future and perturbing actual training initialization."""

import unittest

import numpy as np
import rtm_carry_delivery_reliability_retention as study
import torch


class RetentionChecks(unittest.TestCase):
    def test_causal_index(self):
        gen = np.random.default_rng(202001)
        slots = gen.integers(0, 9, size=(6, 9, 64), dtype=np.uint8)
        idx = study.first_index(slots)
        for n in range(1, 65):
            np.testing.assert_array_equal(
                idx[..., :n], study.first_index(slots[..., :n])
            )
        for s, r in zip(slots.reshape(-1, 64), idx.reshape(-1, 64), strict=True):
            for t, j in enumerate(s):
                self.assertEqual(r[t], t if not j else list(s).index(j))

    def test_first_only_changes_inputs(self):
        slot = np.array([[[0, 1, 2, 1, 0, 2]]])
        x = torch.arange(6).reshape(1, 1, 6, 1, 1)
        batch = (
            x,
            torch.randn(1, 1, 6, 3),
            torch.randn(1, 1, 6),
            torch.from_numpy(slot != 0),
        )
        updated = study.first(batch, slot)
        self.assertEqual(updated[0].flatten().tolist(), [0, 1, 2, 1, 4, 2])
        for j in range(1, 4):
            self.assertIs(updated[j], batch[j])

    def test_probe_copy(self):
        for key in study.model.KINDS[:-1]:
            original = study.model.policy.initial(key)
            sample = study.probe(key)
            self.assertFalse(torch.equal(original, sample))
            self.assertTrue(torch.equal(original, study.model.policy.initial(key)))
            self.assertTrue(torch.equal(study.probe(key), sample))
