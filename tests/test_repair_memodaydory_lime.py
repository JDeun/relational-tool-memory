import unittest
from unittest.mock import patch

import rtm_repair_memodaydory_lime as lime
import torch


class LimeTests(unittest.TestCase):
    def test_detecting_a_change_does_not_guarantee_the_right_policy(self):
        truth = torch.zeros(1, 3, 3, 2, dtype=torch.long)
        truth[0, 1, 0, 0] = 1
        truth[0, 1:, 2, 1] = 1
        pred = torch.zeros_like(truth)
        pred[0, 1, :2, 0] = 1
        pred[0, 2, 2] = 1
        result = lime.transitions(pred, truth)
        self.assertEqual(result["exact_changes"], 3)
        self.assertEqual(result["observed_changes"], 3)
        self.assertEqual(result["detected_changes"], 2)
        self.assertEqual(result["false_changes"], 1)
        self.assertEqual(result["missed_changes"], 1)
        self.assertEqual(result["correct_after_change"], 1)
        self.assertEqual(result["both_correct_on_change"], 1)

    def test_policy_counts_use_histories_and_each_original(self):
        truth = torch.zeros(2, 2, 1, 3, dtype=torch.long)
        truth[1] = 1
        pred = truth.clone()
        pred[0, 1] = 1
        m = torch.zeros(2, 2, 4, dtype=torch.float64)
        with patch.object(lime.k, "policy", return_value=pred.flatten(0, 1)):
            result = lime.measure(m, m, truth, pred)
        self.assertEqual(result["different_from_centered"], 0)
        self.assertEqual(result["original"]["any"], 0)
        self.assertEqual(result["edits"]["action"], 1)
        self.assertEqual(result["edits"]["answer"], 1)
        self.assertEqual(result["all"]["any"], 1)
        self.assertEqual(result["false_changes"], 1)
        self.assertEqual(result["exact_changes"], 0)

    def test_internal_read_uses_trace_state_after_rounding(self):
        payload = torch.zeros(1, 4, dtype=torch.float64)
        state = torch.full((1, 24), 1.001, dtype=torch.float64)
        with (
            patch.object(lime.l.f.s, "base", return_value=(None, None)),
            patch.object(lime.l, "write", return_value=(torch.zeros_like(state), None)),
            patch.object(lime.l.f.s, "trace", return_value=(state, None)),
            patch.object(lime.l, "read", side_effect=lambda x, layout, mode: x[:, :4]),
        ):
            stored, recovered = lime.snapshot(None, 0, payload, "selected")
        self.assertTrue(torch.equal(stored, torch.ones_like(state)))
        self.assertTrue(torch.equal(recovered, torch.ones_like(payload)))

    def test_compensated_slots_match_the_centered_external_values(self):
        base = torch.arange(24, dtype=torch.float64).reshape(1, 24) / 32
        op = torch.zeros(8, 24, dtype=torch.float64)
        for col in range(8):
            start = (col // 2) * 6 + col % 2
            op[col, start : start + 6 : 2] = 1
        m = torch.tensor([[0.31, 0.67, 0.2, 0.09]], dtype=torch.float64)
        expected = lime.l.external(m, centered=True)
        for mode in ("fixed", "selected"):
            delta, layout = lime.l.write(base, op, m, mode)
            recovered = lime.l.read(lime.l.rounded(base + delta), layout, mode)
            self.assertTrue(torch.equal(recovered, expected))

    def test_replay_detects_matrix_mismatch_even_when_decoding_agrees(self):
        m = torch.arange(24, dtype=torch.float64).reshape(2, 3, 4)
        before, edits = m[:, 0], m[:, 1:].flatten(0, 1)
        values = [
            (before, before),
            (edits, edits),
            (before + 1, before),
            (edits, edits),
        ]
        with patch.object(lime, "snapshot", side_effect=values):
            recovered, undo, redo = lime.replay(None, 0, m, "fixed")
        self.assertTrue(torch.equal(recovered, m))
        self.assertFalse(undo)
        self.assertTrue(redo)
