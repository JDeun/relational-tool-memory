"""R1639. Fail closed on missing or modified results, using synthetic tensors."""

import tempfile
import unittest
from pathlib import Path

import numpy as np
import rtm_carry_rollout_seal as trial
import torch


class TransferSealChecks(unittest.TestCase):
    def test_empty(self):
        with tempfile.TemporaryDirectory() as folder, self.assertRaises(AssertionError):
            trial.prepare(Path(folder))

    def test_identity_and_safety(self):
        m = next(iter(trial.runtime.FROZEN))
        ref = {
            "run": 1114,
            "model": m,
            "inputs": trial.trial.TRAIN,
            "report": "sample",
            "matrix": np.eye(8).tolist(),
        }
        u = torch.ones(24576)
        p = ref | {
            "run": 1639,
            "inputs": trial.runtime.HELD,
            "trained": trial.runtime.FROZEN[m],
            "orientation": u.tolist(),
            "loss": [],
            "trainSeconds": 0,
            "readSeconds": 1.0,
            "peakBytes": 1,
            "times": list(trial.runtime.TIMES),
            "checkRows": 3072,
            "checks": dict.fromkeys(
                ("withdraw", "restore", "remove", "first", "currentOnly", "rotate"), 0.0
            ),
            "ordinary": {"sample": {"cases": 612, "maxLogitDelta": 0}},
            "predictions": {
                "frozen": np.zeros((24576, 3)),
                "learned": np.zeros((24576, 3)),
            },
        }
        p["predictions"]["learned"][1] = 1
        self.assertEqual(float(trial.verify(m, p, ref, u).sum()), 3.0)
        for k, v in (
            ("trained", "other"),
            ("matrix", []),
            ("orientation", []),
            ("loss", [1.0]),
            ("checks", p["checks"] | {"withdraw": 0.1}),
            ("ordinary", {}),
            ("checkRows", 2048),
        ):
            with self.assertRaises(AssertionError):
                trial.verify(m, p | {k: v}, ref, u)
        p["predictions"]["learned"][0] = 1
        with self.assertRaises(AssertionError):
            trial.verify(m, p, ref, u)

    def test_real_input(self):
        data = trial.b.fresh.read(trial.source.INPUT)
        trial.runtime.verify(data)
        c = trial.b.fresh.read(trial.source.DIRECT)
        self.assertEqual(trial.trial.digest(c), trial.CONTROL)
        self.assertEqual(c["inputs"], trial.runtime.HELD)
