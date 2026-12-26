"""Hand-set TARRAGON parameters and sealed, synthetic replies."""

import unittest

import rtm_repair_memodaydory_tarragon as t
import torch


class TarragonTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        t.a.r.a.t.setup()

    def test_cache_by_action(self):
        class ReadOnce:
            def __init__(self):
                self.indices = []

            def __getitem__(self, index):
                self.indices.append(index)
                return {5: -1, 10: 1}[index]

        sealed = ReadOnce()
        event = t.Replies(sealed)
        for action in (1, 6, 1, 6):
            self.assertEqual(event.read(action), -1 if action == 1 else 1)
        with self.assertRaises(ValueError):
            event.read(0)
        self.assertEqual(sealed.indices, [5, 10])

    def test_change_from_stop_with_unedited_control(self):
        stack = t.a.r.a.t.make(3)
        params = [torch.zeros_like(p) for p in t.a.r.parameters(7)]
        # B = +1. The first memory coordinate averages tanh(B) and tanh(M).
        # Only M = +1 makes the first port informative. Stop answers are tied.
        params[0][7, 0] = 1
        params[2][0, 0] = 1
        params[6][0, :2] = 6
        params[6][0, 2:4] = -6
        minus, plus = (-1, 1, -1, 1, -1), (-1, 1, -1, 1, 1)
        policy = {
            minus: [0, 1, 0] + [0] * 12,
            plus: [1, 1, 0, 2, 0] + [0] * 10,
        }
        # Only the selected call exists. Any access to another reply fails.
        cases = [(minus, 1, t.Replies({5: -1})), (plus, 1, t.Replies({5: 1}))]
        result = t.audit(stack, params, "1/4", policy, cases)
        self.assertEqual(result["corrected"], 1)
        self.assertEqual(result["controls"], 1)
        self.assertEqual(result["action_changed"], 1)
        self.assertEqual(result["answer_changed"], 1)
        self.assertEqual(result["calls_before"], 0)
        self.assertEqual(result["calls_after"], 1)
        self.assertEqual(result["distinct_replies"], 1)

    def test_restoration_is_exact_even_within_policy_tolerance(self):
        x = torch.tensor([[0.0, 3e-13, 1e-13]], dtype=t.a.DT)
        self.assertEqual(t.pick(x).item(), 0)
        with self.assertRaisesRegex(AssertionError, "undo changed pre"):
            t._require_same({"pre": x}, {"pre": x + 1e-14}, "undo")
