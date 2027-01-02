import unittest

import rtm_repair_memodaydory_sungem as g
import torch


class MixtureTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(26992001)
        u = torch.eye(8, dtype=g.D)[0]
        self.p = g.m.Params(u, g.m.Law())
        self.args = g.episode(26992002, 5, u, self.p, self.p.law)
        self.data = g.create(*self.args[:3], self.p)
        self.net = g.Reader().double()
        del self.net.generic

    def test_mass(self):
        self.assertEqual(self.data.features.shape, (10, 13))
        a, info = self.net.read(self.data)
        torch.testing.assert_close(info[0], self.data.memory)
        torch.testing.assert_close(a, self.net.plain(self.data.x, self.data.r))

    @torch.no_grad()
    def test_replay(self):
        self.net.v.normal_()
        self.net.mixer.weight.normal_()
        a = self.net.read(self.data)[0]
        torch.testing.assert_close(a, self.net.read(self.data, "expanded")[0])
        stats = g.evaluate({"native": self.net}, *self.args, self.p, self.p)
        self.assertLess(stats["max_error"], 1e-9)
        self.assertEqual(sum(v["n"] for v in stats["by_relation"].values()), 10)

    def test_alternate(self):
        late = g.Reader().double()
        late.v = torch.nn.Parameter(torch.zeros(2, 1, dtype=g.D))
        for mode in ("late", "mean_write", "inside"):
            self.assertEqual(late.read(self.data, mode)[0].shape, (10,))
