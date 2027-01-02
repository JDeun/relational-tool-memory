import unittest

import rtm_repair_memodaydory_grebe as a
import torch


class Order(unittest.TestCase):
    def test_stats(self):
        x = torch.tensor([[0, 5, 4, 13], [0, 4, 5, 14]])
        stats = a.infer(a.Events(x, torch.zeros(2)))
        self.assertEqual(stats.tolist(), [[1, 0], [0, 1]])
        self.assertEqual(a.relation(x, stats).tolist(), [1, -1])

    def test_joint(self):
        data = a.draw(357011, 1, 24, 16, 0)
        rel = a.relation(data.words, torch.eye(2))
        q = a.pair(data.words)
        self.assertTrue(
            torch.equal(a.follow(q, rel), q.mean(1) + rel * (q[:, 0] - q[:, 1]) / 2)
        )

    def test_vocab(self):
        d = a.draw(357012, 0, 32, 28)
        self.assertEqual(d.words.shape, (32, 12))
        self.assertTrue(bool(((d.words[:, -1] >= 12) & (d.words[:, -1] < 16)).all()))

    def test_identity(self):
        net = a.t.make(357013)
        d = a.draw(357014, 1, 5, 20, 2)
        batch = a.frame(net, d.words, torch.eye(2))
        w = a.delta(batch.sign, torch.ones(4, 3, 2, dtype=a.DT) / 50)
        for i in a.SITES:
            left = a.signal(net, batch, i, w)
            right = a.signal(net, batch, i, w, True)
            torch.testing.assert_close(left, right, atol=1e-10, rtol=0)

    def test_report(self):
        d = a.Events(torch.tensor([[0, 4, 5, 13], [0, 5, 4, 12]]), torch.tensor([0, 1]))
        z = a.metrics(
            {"write": torch.tensor([-1, 1]), "other": torch.tensor([1, 1])}, d
        )
        self.assertEqual(z["metrics"]["other"]["fixed"], 1)
        self.assertEqual(a.summarize([z, z])["totals"]["other"]["leave_event"], 1)
