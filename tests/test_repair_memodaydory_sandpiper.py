import unittest
from types import SimpleNamespace
from unittest.mock import patch

import rtm_repair_memodaydory_sandpiper as w
import torch


class Recovery(unittest.TestCase):
    def test_prefix(self):
        c = w.l.g.cache.Cache(torch.tensor([1.0]), torch.tensor([2.0]))
        old = w.restored_prior((c, c, c), torch.tensor([3.0]))
        self.assertIs(old[0], c)
        self.assertIs(old[-1].tail, c.tail)
        self.assertEqual(old[-1].state.item(), 3.0)
        self.assertEqual(c.state.item(), 2.0)

    def test_wrong_shape(self):
        c = w.l.g.cache.Cache(None, torch.tensor([1.0]))
        with self.assertRaises(ValueError):
            w.restored_prior((c,), torch.zeros(2))

    def test_sign(self):
        frame = SimpleNamespace(
            d=torch.zeros(1, 1),
            k=torch.zeros(1, 3, 1, 2),
            b=torch.zeros(1, 3),
            q=torch.tensor([[[1.0, 0.0]]]),
            cache=SimpleNamespace(state=torch.ones(1, 1, 2, 1)),
        )
        before = torch.tensor([[[[2.0], [1.0]]]])

        def read(stack, item, delta, direction):
            return ((item.cache.state + delta) * direction[..., None]).sum(-2)

        with patch.object(w.r.t, "hidden", read):
            diff, value = w.recover(None, frame, before - frame.cache.state)
        self.assertEqual(diff.flatten().tolist(), [1.0, 0.0])
        self.assertAlmostEqual(value.item(), (2 / (1 + 1e-6)) ** 0.5, places=6)

    def test_ledger(self):
        m = w.ledger(
            {
                "new_prefill": 16,
                "new": 24,
                "old": 7,
                "all": 59,
                "full_new": 80,
                "splits": 1,
                "skipped": 3,
            }
        )
        self.assertEqual(m["replace_start"], 47)
        self.assertEqual(m["new_network_steps"], 40)
        self.assertEqual(m["differential_reads"], 7)
