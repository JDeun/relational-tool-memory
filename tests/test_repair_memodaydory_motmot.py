"""Small, non-study inputs for MOTMOT."""

import unittest

import rtm_repair_memodaydory_motmot as m
import torch


class Hand(unittest.TestCase):
    def test_bayes(self):
        roles = torch.arange(16)[None, :] < torch.tensor([8, 8, 8])[:, None]
        errors = torch.arange(16)[None, :] < torch.tensor([2, 14, 8])[:, None]
        r = m.Record(
            roles, errors, torch.ones(3, dtype=torch.bool), torch.tensor([1, 0, -1])
        )
        self.assertEqual(
            m.buy(*m.proportions(r), r.passive).tolist(), [True, True, False]
        )
        self.assertEqual(m.posterior(r).post.tolist(), [70 / 76, 70 / 76, 10 / 16])
        self.assertTrue(torch.equal(m.flip(m.flip(r)).roles, r.roles))
        changed = m.flip(r, torch.tensor([False, False, True]))
        self.assertEqual(m.posterior(changed).prior.tolist(), [0.5, 0.5, 7 / 16])

    def test_minimal_pair(self):
        a = torch.eye(8, dtype=m.DT)[0]
        x, r, y, agree = m.dataset(73, 6, a)
        torch.testing.assert_close(x[::2, 1], x[1::2, 1], atol=0, rtol=0)
        torch.testing.assert_close(
            (x[::2, 0] - x[1::2, 0]).abs(), 3.2 * a.expand(6, -1)
        )
        self.assertTrue((agree[:, 0] != agree[:, 1]).all())
        self.assertEqual(y.shape, (6, 2))
        self.assertEqual(m.features(x, m.posterior(r).post).shape, (12, 25))

    def test_last_read(self):
        q = torch.ones((2, 2, 2, 3), dtype=m.DT)
        k = q[:, :, None].expand(2, 2, 3, 2, 3)
        v = torch.zeros((2, 2, 3, 4, 2), dtype=m.DT)
        v[:, 1, 2] = 1
        g = q.new_zeros(2, 2, 4)
        beta = q.new_ones(2, 2, 3, 4)
        s, query = m.state_before_read(q, k, v, g, beta)
        torch.testing.assert_close(s, query[..., None].expand_as(s))

    def test_writer(self):
        torch.manual_seed(39)
        cfg, w, _ = m.fixture(91, rows=2, length=2)
        net = m.Dory(cfg, w, m.recurrent)
        data = m.dataset(101, 4, torch.eye(8, dtype=m.DT)[0])
        p = m.prepare(net, data.x)
        model = m.Reader("write")
        q = m.posterior(data.record).post
        out = model(net, p, q)
        torch.testing.assert_close(
            out[0], m.independent(net, data.x, q, model), rtol=0, atol=1e-10
        )
        self.assertTrue(
            all(m.check_edit(net, model, p, data.record, data.labels, out)[0].values())
        )
        out[0].sum().backward()
        self.assertGreater(float(model.writer[0].weight.grad.abs().sum()), 0)
        for name in m.TRAINED:
            self.assertEqual(m.Reader(name)(net, p, q)[0].shape, (4, 2))

    def test_contrasts(self):
        x = torch.tensor([[True, False], [True, True]])
        self.assertEqual(m.compare(x, ~x), {"fixed": 3, "lost": 1, "net": 2})
