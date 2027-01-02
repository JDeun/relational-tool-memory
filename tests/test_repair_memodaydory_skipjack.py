import unittest

import rtm_repair_memodaydory_skipjack as k
import torch


class TestMechanisms(unittest.TestCase):
    def test_switch(self):
        z = k.initial()
        self.assertTrue(torch.equal(z, k.move(z, z)))
        self.assertTrue(torch.equal(k.TRANSITION.sum(1), torch.ones(6, dtype=k.D)))

    def test_disagreement(self):
        z = k.initial()
        w = torch.tensor([1, 3, 5, 1], dtype=k.D).log().expand(6, -1)
        y, c = k.update(z, w)
        self.assertAlmostEqual(float(y[0, 2:].sum()), 5 / 7)
        self.assertEqual(c, 0)
        nxt = k.move(z, y)
        self.assertAlmostEqual(float(nxt[4, 2:].sum()), 0.5)
        self.assertTrue(torch.equal(nxt[5], z[5]))
        self.assertAlmostEqual(float(nxt[0, 2:].sum()), 5 / 7)

    def test_small_stream(self):
        r = k.stream(k.o.seeds(4107001, 1)[0], k.B, (1, 3, 1), 8)
        rep = k.report([r])
        d = rep["summary"]["direct"]
        self.assertEqual(d["different_answers"] + d["different_action"], 0)
        self.assertEqual(d["enet_gap"], 0)
        self.assertEqual(len(rep["separate"]), 5)
        self.assertLess(rep["direct_error"], 1e-10)
        self.assertTrue(all(0 <= v["epair"] <= 40 for v in r["arms"].values()))
