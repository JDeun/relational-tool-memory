import unittest

import numpy as np
import rtm_repair_memodaydory_mossyharborfinch as c
import torch


class Cell(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        self.seed = 249566001
        self.counts = c.a.train(self.seed)

    def test_precision(self):
        f = c.r.Filter(*c.sharpen(self.counts[1]))
        for n in range(25):
            w = c.both(f)
            self.assertEqual(sum(w[:10]), sum(f.w[:10]))
            self.assertEqual(w[10:], f.w[10:])
            self.assertEqual(sum(x > 0 for x in w[:10]), 1 if n < 6 else 10)
            f.observe(((4, n % 2), (2, (n // 3) % 2)))

    def test_gradients(self):
        data0 = c.collect(self.seed, 2, 7, self.counts)
        data = tuple(torch.tensor(v[:, None], dtype=torch.float64) for v in data0)
        params = [
            torch.tensor(w, dtype=torch.float64, requires_grad=True)
            for w in c.init(self.seed)
        ]
        for carry in (True, False):
            loss = c.forward(data, params, carry)[0]
            g = torch.autograd.grad(loss, params)[1]
            self.assertEqual(bool(g.abs().sum() > 0), carry)
            with torch.no_grad():

                def eval_at(e, carry=carry):
                    p = [v.clone() for v in params]
                    p[1][3, 5] += e
                    return c.forward(data, p, carry)[0].item()

                approx = (eval_at(1e-5) - eval_at(-1e-5)) / 2e-5
                self.assertAlmostEqual(g[3, 5].item(), approx, places=7)

    def test_rollout(self):
        data = c.samples(self.seed, self.counts)
        initial = c.init(self.seed)
        nets = []
        for active in (True, False):
            net, s = c.fit(data, initial, active)
            self.assertEqual(s[0], 768)
            nets.append(net)
        self.assertGreater(np.abs(nets[0][1] - nets[1][1]).sum(), 0)
        for k in (0, 7):
            v = c.validate(self.seed, k, self.counts, *nets)
            self.assertEqual(v["diag"]["revision"], 3)
            self.assertEqual(v["scores"]["memory"], v["scores"]["direct"])
