import unittest

import rtm_repair_memodaydory_sungrebe as s
import torch


class Native(unittest.TestCase):
    def test_one(self):
        state = torch.tensor([[1.0, 0.0], [0.0, 1.0], [1.0, 1.0]], dtype=s.D)
        torch.testing.assert_close(
            s.belief(state), torch.tensor([0.5625, -0.5625, 0.0], dtype=s.D)
        )
        self.assertTrue((s.belief(state, mismatch=1) == 0).all())

    def test_freeze_and_schedule(self):
        for k in s.TRAIN:
            self.assertEqual(sum(s.schedule(k)), 128)
            self.assertEqual(len(s.schedule(k)), 320)

    def test_revision(self):
        x = torch.zeros(1, 2, 2, 8, dtype=s.D)
        a = torch.ones(1, 2, 5, dtype=s.D)
        t = s.Data(x, a, a, a)
        self.assertEqual(s.counts(s.damage(t)).tolist(), [[[4.0, 1.0], [5.0, 0.0]]])
        self.assertTrue(torch.equal(t.report, s.damage(s.damage(t)).report))

    def test_expansion(self):
        torch.manual_seed(18101099)
        net = s.Reader().double()
        x = torch.arange(32, dtype=s.D).reshape(1, 2, 2, 8) / 9
        a = torch.tensor([[0.2, -0.6]], dtype=s.D)
        p = net.read(x, a)[0]
        torch.testing.assert_close(net.read(x, a, "expanded")[0], p, rtol=0, atol=1e-12)
        h = net.stem(x)
        self.assertTrue(torch.equal(s.combine(h, torch.ones_like(a)), h[:, :, 1]))
