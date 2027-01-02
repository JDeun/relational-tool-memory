"""Synthetic-only checks of the layer 27 replay audit."""

import json
import unittest
from unittest.mock import patch

import numpy as np
import rtm_repair_memodaydory_probe_restore as audit


class ProbeRestore(unittest.TestCase):
    def setUp(self):
        self.x = np.tile(np.array([1.0, -0.0, -0.0], np.float32), (8, 1))
        self.history = np.ones((4, 2, 2), np.int8)
        self.params = {
            k: np.zeros((4, 3)) for k in ("individual", "common", "difference")
        }
        self.params["individual"][1, 1] = 1
        self.params["individual"][2, 2] = 1
        self.params["relation"] = np.zeros((4, 6))
        self.params["relation"][1, 3] = 1
        self.params["scales"] = np.ones((4, 2))

    def test_equal_inputs_and_reversal(self):
        self.x.flags.writeable = False
        self.history.flags.writeable = False
        report = audit.verify(self.x, self.x, self.history, self.params)
        self.assertEqual(
            json.loads(json.dumps(report)),
            {
                "removedChangedRows": 0,
                "flippedChangedRows": 32,
                "nonzeroRows": 8,
                "restoredRows": 56,
            },
        )

    def test_cancellation_and_single_setting_effect(self):
        self.history[:, 1, :] = -1
        report = audit.verify(self.x, self.x, self.history, self.params)
        self.assertEqual(
            report,
            {
                "removedChangedRows": 16,
                "flippedChangedRows": 16,
                "nonzeroRows": 0,
                "restoredRows": 56,
            },
        )

    def test_signed_zero_distinguishes_rows_and_replay_errors(self):
        y = self.x.copy()
        y[1:3, 1:] = 0.0
        self.assertEqual(audit._changed(self.x, y), 2)
        real = audit.propose
        count = 0

        def perturb(*args):
            nonlocal count
            result = real(*args)
            count += 1
            if count == 3:
                result["delta"][0, 1] = -0.0
            return result

        with (
            patch.object(audit, "propose", side_effect=perturb),
            self.assertRaises(ArithmeticError),
        ):
            audit.verify(self.x, self.x, self.history, self.params)

    def test_short_history_cannot_certify_all_edits(self):
        with self.assertRaises(ValueError):
            audit.verify(self.x, self.x, self.history[:, :1], self.params)
