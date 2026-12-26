import unittest

import rtm_repair_memodaydory_sightline as s
import torch


class SightlineTest(unittest.TestCase):
    def test_scoring(self):
        paths = torch.tensor([[1, 1, 0], [2, 1, 2]])
        _, pre, post = s.answers(paths, torch.tensor([3, 2]), "joint")
        self.assertEqual(pre.tolist(), [[False, False], [False, True]])
        self.assertEqual(post.tolist(), [[False, True], [True, True]])

    def test_update(self):
        net = s.g.network(9)
        log = torch.tensor(
            [[[[0, 0], [0, 0]], [[0, 1], [1, 0]]], [[[0, 0], [0, 0]], [[0, 0], [1, 1]]]]
        )
        theta = torch.arange(116, dtype=torch.double) / 120
        cases = s.a.targets(s.k.GRID[:2], 13)
        values = s.audit(net, log, theta, cases, torch.zeros(32, dtype=torch.double))
        self.assertEqual(values["counts"], 1)
        self.assertEqual(values["1F"], [0, 0])
        self.assertEqual(values["1joint"], [0, 0])

    def test_zero(self):
        y = s.t.gains(torch.zeros(3, dtype=torch.double))
        self.assertEqual(s.t.choose(y, 0.5, "F").tolist(), [3] * 3)
