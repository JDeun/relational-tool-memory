import unittest

import rtm_repair_memodaydory_chronometer as t
import torch


class ChronometerTest(unittest.TestCase):
    def test_change(self):
        b = torch.zeros(65, 8, dtype=torch.long)
        x = t.amend(b)
        self.assertEqual(x.shape, (32, 8))
        self.assertEqual(int(x[:, 0].sum()), 32)
        self.assertEqual(int(b.sum()), 0)

    def test_stats(self):
        x = t.g.statistics(t.g.emission())
        net = t.g.network(421)
        torch.testing.assert_close(t.means(x), t.g.memory(net, x).mean)

    def test_assess(self):
        answers = torch.tensor([[[1, 0, 2, 3], [3, 1, 2, 1]]])
        out = torch.zeros(1, 4, 2, 3, dtype=torch.long)
        out[0, 0, 0, 1] = 2
        result = t.assess(out, answers)
        self.assertEqual(
            [result[k] for k in ("F", "H", "J", "checks", "correctBits", "bits")],
            [1, 4, 1, 1, 5, 12],
        )

    def test_pairing(self):
        schedule = t.schedule()
        self.assertEqual(len(schedule), 18)
        self.assertEqual(len(set(schedule)), 18)
        self.assertEqual(len({m for _, m in schedule[::6]}), 3)

    def test_replies(self):
        prior = torch.eye(6, dtype=t.g.DT)
        obs = torch.zeros(6, 2, 2, 2, dtype=torch.long)
        r = t.replies(prior, prior.new_zeros(6), obs)
        self.assertEqual(r.shape, (6, 2, 3))
        self.assertEqual(int(r[:, :, 1:].sum()), 0)
        self.assertEqual(r[:, 0, 0].tolist(), [0, 0, 0, 0, 1, 1])
