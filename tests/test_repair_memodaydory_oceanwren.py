import unittest

import numpy as np
import rtm_repair_memodaydory_oceanwren as o
import torch


class Objective(unittest.TestCase):
    def test_loss(self):
        rng = np.random.default_rng(984431)
        m = o.r.train(rng)
        batch, z = o.l.batch(rng, 8, 0)
        _, h, v = o.a.data(m, batch)
        freq, score = o.likelihood(m, batch.query, z, h, v)
        y = o.w.fire(batch.query, z)
        _, link = o.r.plan(m, batch.query, {"old": h + v})
        val = o.vec([0.32] * len(y)).requires_grad_()
        loss = o.response(val, *map(o.vec, (h, v, freq, score)))
        mass = o.c.norm(h + 0.32 * v) * freq
        prob = o.d.h.blend(link, mass / mass.sum(1, keepdims=True))
        both = prob[np.arange(len(y)), y @ o.r.KEY]
        p = prob @ o.c.BITS
        expected = -0.5 * (np.log(both).mean() + np.log(np.where(y, p, 1 - p)).mean())
        self.assertAlmostEqual(loss.item(), expected)
        loss.backward()
        self.assertTrue(torch.isfinite(val.grad).all())
