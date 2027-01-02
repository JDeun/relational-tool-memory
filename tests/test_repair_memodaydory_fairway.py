import unittest

import rtm_repair_memodaydory_fairway as f
import torch


class TestFairway(unittest.TestCase):
    def test_schedule(self):
        rows = list(f.schedule())
        self.assertEqual(len(rows), 42)
        self.assertEqual(len(set(rows)), 42)

    def test_branch_access(self):
        log = []

        def ask(i, j):
            log.extend(zip(i.tolist(), j.tolist(), strict=True))
            return torch.tensor([0, 2, 1])[i] & (2 - j)

        root = torch.tensor([0, 1, 2])
        mask = torch.tensor([[0] * 4, [2, 2, 3, 3], [1, 1, 1, 1]])
        plan = f.m.Plan(torch.tensor([[0] * 4, [1, 1, 2, 3], [0, 1, 0, 1]]), mask, root)
        actual = f.follow(plan, torch.arange(3), ask)
        self.assertEqual(log, [(1, 0), (2, 1), (1, 1)])
        self.assertEqual(actual.tolist(), [[0, 0, 0], [2, 3, 1], [1, 1, 2]])

    def test_observation(self):
        events = torch.zeros((2, 2, 4, 8, 2), dtype=torch.uint8)
        events[0, 1, 3, :, 0] = 1
        flip = torch.tensor([[True, False], [False, True]])
        x = f.probe(
            events,
            flip,
            torch.tensor([0, 1]),
            torch.tensor([0, 1, 0, 1]),
            torch.tensor([0, 0, 1, 1]),
        )
        self.assertEqual(x.tolist(), [2, 0, 1, 1])

    def test_empty(self):
        vals = torch.empty(0, dtype=torch.long)
        t = f.probe(
            torch.ones(1, 2, 4, 8, 2, dtype=torch.uint8),
            torch.zeros(1, 2, dtype=torch.bool),
            torch.tensor([0]),
            vals,
            vals,
        )
        self.assertEqual(t.tolist(), [])
