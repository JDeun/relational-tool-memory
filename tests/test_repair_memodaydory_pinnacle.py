import unittest

import rtm_repair_memodaydory_pinnacle as p
import torch


class PinnacleTest(unittest.TestCase):
    def test_permissions(self):
        records = torch.zeros(4, 8, 2, 2, dtype=torch.long)
        signals = torch.tensor([[0, 1], [1, 9], [0, 9], [1, 9]])
        calls = []

        def infer(freq):
            calls.append(len(freq))
            return torch.tensor([0.0, 1.0, -1.0, 0.0])[-len(freq) :]

        bits = torch.tensor([True, False, False, False])
        for eager in (True, False):
            path = p.reply(infer, eager, records, bits, signals)
            self.assertEqual(
                path.tolist(), [[1, 1, 2], [0, 1, 0], [0, 1, 0], [0, 1, 0]]
            )
        p.reply(infer, False, records, ~torch.zeros_like(bits), signals)
        self.assertEqual(calls, [4, 3])

    def test_edit(self):
        old = torch.zeros(128, 8, 2, 2, dtype=torch.long)
        fresh = p.amend(old)
        self.assertEqual(int(old.sum()), 0)
        self.assertEqual(int(fresh[:, 0, 1, 0].sum()), 32)
        self.assertEqual(int(fresh.sum()), 32)

    def test_schedule(self):
        self.assertEqual(len(set(p.schedule())), 18)
        self.assertEqual(len({m for r, m in p.schedule()[::6]}), 3)
