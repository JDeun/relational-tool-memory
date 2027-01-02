import unittest

import rtm_repair_memodaydory_grassquit as q
import torch


class Crossing(unittest.TestCase):
    def test_runner_up(self):
        self.assertFalse(q.passed(torch.tensor([0.0, 7.0, -1.0])))
        self.assertTrue(q.passed(torch.tensor([-1.0, 8.0, 0.0])))
        self.assertFalse(q.passed(torch.tensor([-1.0, 8.0, 7.0])))

    def test_percentile(self):
        self.assertEqual(
            q.counts(list(range(1, 21))),
            {"max": 20, "p95": 19, "mean": 10.5, "median": 10.5},
        )

    def test_no_information(self):
        v = torch.zeros(8, dtype=q.m.g.D)
        stopped, _ = q.sample(q.m.Tool(14102597, v, 2), v)
        self.assertEqual([len(s.setting) for s in stopped.values()], [32, 32])
