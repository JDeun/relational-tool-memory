import unittest
from types import SimpleNamespace
from unittest.mock import patch

import rtm_repair_memodaydory_lemur as l
import torch


class GreedyReplay(unittest.TestCase):
    def test_question_order_and_three_flips(self):
        self.assertEqual(l.tokens().tolist(), list(range(8, 16)) * 4)
        history = torch.ones((4, 8, 2), dtype=l.t.DT)
        history[1, :3, 1] = -1
        before = l.summarize(history, False)
        after = l.summarize(history, True)
        self.assertEqual(before[8, 0].tolist(), [0.8, 0.2])
        self.assertEqual(after[8, 0].tolist(), [0.2, 0.8])
        self.assertEqual(after[7, 0].tolist(), [0.2, 0.2])
        self.assertTrue(torch.equal(after[8], after[15]))
        self.assertEqual(after[:, 1:].count_nonzero().item(), 0)

    def test_first_includes_never(self):
        old = torch.tensor([[1, 2, 3], [2, 3, 4], [3, 4, 5]])
        new = torch.tensor([[2, 2, 4], [2, 3, 4], [3, 1, 5]])
        self.assertEqual(l.first(old, new).tolist(), [0, 3, 1])

    def test_greedy_tie_and_forced_input(self):
        net = SimpleNamespace(w={l.EMBED: torch.tensor([[1.0], [1.0], [-1.0]])})
        stack = SimpleNamespace(ctx=SimpleNamespace(net=net), prev=())
        effect = object()

        def fake_step(stack, prev, word, site, delta, direct):
            return prev, SimpleNamespace(hidden=torch.ones((len(word), 1)))

        with patch.object(l, "step", side_effect=fake_step) as step:
            free = l.drive(stack, 2, effect)
            self.assertIs(step.call_args_list[0].args[4], effect)
            self.assertTrue(
                all(call.args[4] is None for call in step.call_args_list[1:])
            )
            self.assertTrue(torch.equal(free.ids[:, 1:], free.choices[:, :-1]))
            self.assertEqual(free.choices.count_nonzero().item(), 0)
            forced = l.drive(stack, 2, effect, torch.ones_like(free.ids))
            self.assertTrue(bool((forced.ids == 1).all()))
            self.assertTrue(torch.equal(forced.choices, free.choices))
