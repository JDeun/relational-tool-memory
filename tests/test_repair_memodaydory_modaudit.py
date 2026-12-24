"""Artificial study with held-out seeds. Never loads real observations or prompts."""

import unittest
from unittest.mock import patch

import numpy as np
import rtm_repair_memodaydory_modcheck as auditor
from rtm_repair_memodaydory_modscore import evaluate
from rtm_repair_memodaydory_modulate import project


class SyntheticAudit(unittest.TestCase):
    def test_audit_accepts_proxy_pipeline_rejects_corruption(self):
        generator = np.random.default_rng

        def synthetic(seed):
            return generator(seed + 553)

        rng = generator(71)
        old = rng.choice([-1, 1], size=(512, 32))
        truth = rng.choice([-1, 1], size=(512, 2, 32))
        observed = rng.integers(0, 9, (512, 3, 2, 2, 1, 32)) / 8.0
        bank = {
            "prob": np.concatenate((observed, observed), axis=3),
            "old": old,
            "truth": truth,
        }
        raw = {"scores": rng.integers(-8, 9, (7, 8, 4, 2)).astype(np.float32)}
        with (
            patch.object(np.random, "default_rng", synthetic),
            patch.object(auditor, "replay"),
            patch.object(auditor.plan, "read"),
        ):
            seal = project(raw["scores"], old, bank["prob"][..., 0, :])
            design = generator(976554)
            mask = design.permutation([0] * 4 + [1] * 4)
            flip = design.integers(2, size=(8, 2))
            layout = design.permutation(32).reshape(8, 4)
            result = evaluate(seal, truth, mask, flip, layout)
            check = auditor.check(bank, raw, seal, result)
            self.assertTrue(check["reproduced"])
            self.assertTrue(check["restored"])
            self.assertEqual(check["improved"], result["improved"])
            self.assertEqual(check["internal"], result["internal"])
            seal["pred"][5, 6, 0, 1, 1, 1, 1, 0] ^= True
            with self.assertRaises(AssertionError):
                auditor.check(bank, raw, seal, result)
