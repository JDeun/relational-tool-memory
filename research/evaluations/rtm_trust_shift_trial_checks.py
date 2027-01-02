"""Adversarial checks for the R1412 lock, pairing, memory state and adoption gate."""

import unittest
from itertools import product

import numpy as np
import rtm_trust_shift_trial as trial
import torch

model, grade = trial.model, trial.grade


class TrialChecks(unittest.TestCase):
    def test_memory(self):
        x = torch.eye(8)
        w = torch.arange(64, dtype=torch.float32).reshape(8, 8)
        state = model.Memory(x)
        state.replace(x, w)
        orig = state.writes.clone()
        state.withdraw()
        self.assertTrue(torch.equal(state.context[:, 2], x[:, 3]))
        self.assertFalse(state.writes.any())
        altered = x.clone()
        altered[:, 1] = 1
        state.replace(altered, w)
        self.assertTrue(torch.equal(orig[:, :, 0], state.writes[:, :, 0]))
        self.assertFalse(torch.equal(orig[:, :, 1], state.writes[:, :, 1]))
        state.replace(x, w)
        self.assertTrue(torch.equal(orig, state.writes))
        with self.assertRaises(AssertionError):
            state.replace(1 - x, w)

    def test_ceiling(self):
        p, c = np.random.default_rng(141209).uniform(size=(2, 7))
        rows = np.array(list(product(range(2), repeat=7)))
        best = (((c - rows) ** 2 - (p - rows) ** 2).mean(1)).max()
        self.assertAlmostEqual(grade.ceiling(p, c).mean(), best)
        self.assertEqual(grade.ceiling(p, p).max(), 0)

    def test_pairing(self):
        data = np.broadcast_to(np.arange(16)[:, None, None], (16, 8, 64))
        counts = grade.prior.draws()
        result = grade.prior.compare(grade.paired(data), counts)
        np.testing.assert_array_equal(result["byCohort"], np.arange(8) + 4)
        np.testing.assert_array_equal(result["families"], np.arange(4) + 6)
        reflected = np.r_[data[:8], -data[:8]]
        self.assertEqual(
            grade.prior.compare(grade.paired(reflected), counts)["bounds"], [0.0, 0.0]
        )

    def test_guard_and_controls(self):
        y = np.zeros((16, 8, 64), int)
        same = np.arange(16) < 8
        link = np.tile([True, False], (16, 4))
        phase = y.copy()
        for j in range(4):
            phase[:, j, 10:18] = 1 + j % 2
            phase[:, j, 18:] = 3 + j % 2
        names = [
            "same",
            "reversed",
            "old",
            "neither",
            "simple",
            "simple_old",
            "simple_fresh",
            "fresh",
            "off",
            "joint",
            grade.PRIMARY,
        ]
        arms = {
            k: np.full(y.shape, 0.7)
            for k in names + [str(i) for i in range(38 - len(names))]
        }
        arms[grade.PRIMARY][:] = 0.0
        arms["off"][:] = arms["joint"][:] = 0.4
        counts = grade.prior.draws()[:25]

        def score():
            return grade.grade(y, link, phase, same, arms, y, counts)

        results = score()
        self.assertTrue(
            results["pass"] and results["jointPass"] and results["historyAdds"]
        )
        arms["fresh"][:] = 0.35
        self.assertFalse(score()["historyAdds"])
        arms["0"][:] = 0.01
        self.assertFalse(score()["pass"])
        arms["0"][:] = 0.7
        arms[grade.PRIMARY][phase == 4] = 0.41
        self.assertFalse(score()["guard"])
        with self.assertRaises(AssertionError):
            grade.grade(y, link, phase, ~np.zeros_like(same), arms, y, counts)

    def test_seal_before_any_issuance(self):
        from unittest.mock import patch

        with (
            patch.object(trial, "load", return_value=([], [], {}, "expected")),
            patch.object(trial.verify, "publication") as remote,
            patch.object(trial.provider, "outcomes_for") as witness,
        ):
            with self.assertRaises(AssertionError):
                trial.acquire("wrong")
            remote.assert_not_called()
            witness.assert_not_called()
