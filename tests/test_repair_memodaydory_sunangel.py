import unittest

import rtm_repair_memodaydory_sunangel as a
import torch


class SymmetryTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(26993001)
        self.axis = torch.eye(8, dtype=a.D)[0]
        self.p = a.m.Params(self.axis, a.m.Law(strength=1.6))
        self.args = a.g.episode(26993002, 6, self.axis, self.p, self.p.law)

    @torch.no_grad()
    def test_exchange(self):
        model = a.Exchange(self.p, "warm")
        data = a.g.create(*self.args[:3], self.p)
        y = model.predict(data)[0]
        swapped = data._replace(x=data.x.flip(1), r=-data.r)
        self.assertLess(a.agree(y, model.predict(swapped)[0]), 1e-10)
        self.assertLess(a.agree(y, model.predict(data, "expanded")[0]), 1e-10)

    @torch.no_grad()
    def test_compact(self):
        fresh, history = a.adapt(self.args[0], self.p, 2)
        self.assertGreaterEqual(history[-1], history[0] - 1e-12)
        model = a.Exchange(self.p, "warm")
        row = a.evaluate({"warm": model}, model, self.p, fresh, *self.args)
        row["prior"] = fresh.law.c
        total = a.summarize([row, row])
        self.assertEqual(total["n"], 24)
        self.assertEqual(total["arms"]["direct"]["single"]["delta"], 0)
