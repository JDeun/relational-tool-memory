import unittest
from types import SimpleNamespace
from unittest.mock import patch

import rtm_repair_memodaydory_shrew as s
import torch


class DeferredGeneration(unittest.TestCase):
    def test_first_records_by_tool(self):
        records = torch.ones((8, 6, 2), dtype=s.l.t.DT)
        records[1, :2, 1] = -1
        for n, pair in ((0, [6, 2]), (2, [2, 6]), (4, [-2, 2])):
            delta = s.summarize(records, n)
            self.assertEqual((8 * delta[32, 0]).tolist(), pair)
            self.assertTrue(torch.equal(delta[32], delta[63]))
            self.assertFalse(torch.equal(delta[31], delta[32]))
            self.assertEqual(delta[:, 1:].count_nonzero().item(), 0)
        with self.assertRaises(ValueError):
            s.summarize(records, 6)

    def test_no_prefix_choices(self):
        fixed = torch.tensor([[5, 6, 7, 8]])
        delta = object()

        def fake_step(stack, prev, word, site, effect, direct):
            return prev, SimpleNamespace(hidden=word)

        with (
            patch.object(s, "prefix", return_value=fixed),
            patch.object(s, "effects", return_value=delta),
            patch.object(s.l, "step", side_effect=fake_step) as step,
            patch.object(
                s.l, "logits", return_value=torch.tensor([[0.0, 1.0]])
            ) as logits,
        ):
            out = s.drive(SimpleNamespace(prev=()), 0)
        self.assertEqual(logits.call_count, 16)
        self.assertEqual(out.ids.tolist(), [[5, 6, 7, 8, 3] + [1] * 15])
        self.assertEqual(out.choices.tolist(), [[-1] * 4 + [1] * 16])
        self.assertIs(step.call_args_list[0].args[4], delta)
        self.assertTrue(all(c.args[4] is None for c in step.call_args_list[1:]))

    def test_count_only_generated(self):
        old = torch.zeros((256, 20), dtype=torch.long)
        new = old.clone()
        new[:, :4] = 7
        new[0, 4] = new[33, 19] = 1
        report = s.changes(old, new)
        self.assertEqual(report["changed_tokens"], 2)
        self.assertEqual(report["first_changed"], [1] + [0] * 14 + [1])
        self.assertEqual(report["later_after_same_first"], 1)
        self.assertEqual(report["unchanged"], 254)
        self.assertEqual(report["changed_rows_by_tool"], [1, 1] + [0] * 6)
