import unittest

import rtm_repair_memodaydory_hawse as h
import torch


class HawseTest(unittest.TestCase):
    def test_schedule(self):
        jobs = list(h.schedule())
        self.assertEqual(len(jobs), 36)
        self.assertEqual(len(set(jobs)), 36)
        self.assertEqual(len({jobs[i][2] for i in [0, 12, 24]}), 3)

    def test_identical_signals(self):
        for m in (1, 2):
            s = torch.tensor([1, 0, 1, 0]).view(1, 4, 1).expand(1, 4, m)
            log = h.p.Log(s, 1 - s[:, :3], 0)
            pi, prob = h.p.filter_log(log)
            q, z = h.reduce(log)
            self.assertEqual(q.size(1), 3)
            for i in range(m + 1):
                self.assertTrue(torch.equal(q[:, 1:3], pi[:, 2 * i + 1 : 2 * i + 3]))
                self.assertTrue(torch.equal(z[:, 1:3], prob[:, 2 * i + 1 : 2 * i + 3]))
            q, _ = h.reduce(log._replace(rho=1))
            self.assertEqual(q.size(1), pi.size(1))

    def test_observation(self):
        policy = h.n.Plan(torch.tensor([[0, 1, 2], [2, 1, 0]]), torch.tensor([1, 0]))
        data = {
            "signals": torch.tensor([[0, 0], [1, 0]]),
            "tools": torch.tensor([1, 0]),
        }
        self.assertEqual(h.apply(policy, data).tolist(), [[1, 0], [2, 2]])

    def test_layout(self):
        for scope, expected in (("single", 1), ("joint", 2)):
            self.assertEqual(len(h.request(scope)), expected)
        self.assertRaises(KeyError, h.request, "missing")
