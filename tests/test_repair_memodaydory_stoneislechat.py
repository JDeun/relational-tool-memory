import unittest

import rtm_repair_memodaydory_stoneislechat as b
import torch


class Delta(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        self.seed = 252366001

    def test_layers(self):
        params = tuple(torch.tensor(x, dtype=torch.float64) for x in b.init(self.seed))
        x = params[0][:3]
        s = params[2][0, :, :8].expand(3, -1, -1).clone()
        out = b.layer(x, s, params[2][0], False)
        ref = b.layer(x, s, params[2][0], True)
        for u, v in zip(out, ref, strict=True):
            torch.testing.assert_close(u, v, atol=1e-12, rtol=0)

    def test_learn(self):
        counts = b.m.train(self.seed, b.z.Clock)
        data, y = b.training(self.seed, counts)
        self.assertEqual(y.shape, (24, 32, 8))
        nets = [b.fit(data, y, b.init(self.seed), site, 2) for site in range(3)]
        for row in b.validate(self.seed, counts, nets):
            self.assertEqual(row["scores"]["memory"], row["scores"]["direct"])
            self.assertEqual(row["diag"]["revision"], 3)
