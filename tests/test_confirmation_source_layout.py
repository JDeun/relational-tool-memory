import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import rtm_carry_online_budget_confirmation_source_layout as trial
import torch


class LayoutTest(unittest.TestCase):
    def test_counterfactual_keeps_hidden_weights(self):
        d = {f"param_0_hidden_{k}": np.array([float(k)]) for k in range(5)}
        for arm in ("hidden", "cut", "reset"):
            p = trial.parameters(d, 0, arm)
            self.assertEqual([float(t.item()) for t in p], list(range(5)))
            self.assertFalse(any(v.requires_grad for v in p))
        with self.assertRaises(ValueError):
            trial.parameters(d, 0, "missing")
        d["param_0_hidden_2"][0] = np.inf
        with self.assertRaises(ValueError):
            trial.parameters(d, 0, "hidden")

    def test_check_predictions_and_state(self):
        x = torch.ones(7, 4, dtype=trial.core.FP)
        self.assertEqual(trial.match(x, x, x.numpy(), x.numpy()), [0, 0])
        for a, b in ((x, x + 0.0001), (x + 0.0001, x)):
            with self.assertRaises(AssertionError):
                trial.match(a, b, x.numpy(), x.numpy())

    def test_no_replacement(self):
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "new.npz"
            path.write_bytes(b"test")
            with self.assertRaises(ValueError):
                trial.load("qwen", path)
