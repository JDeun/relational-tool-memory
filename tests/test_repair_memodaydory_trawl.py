import unittest

import rtm_repair_memodaydory_trawl as v
import torch


class TestTrawl(unittest.TestCase):
    def test_shift(self):
        p = torch.tensor([[0.5, 0, 0.25, 0.25], [0.5, 0.5, 0, 0]], dtype=torch.double)
        a = torch.tensor([0, 1])
        b = torch.tensor([2, 0])
        m = torch.tensor([0.375, 0.125], dtype=torch.double)
        r = v.shift(p, m, a, b)
        self.assertEqual(r.tolist(), [[0.125, 0, 0.625, 0.25], [0.625, 0.375, 0, 0]])
        self.assertTrue(torch.equal(v.shift(r, m, b, a), p))

    def test_own_only(self):
        two = torch.tensor(
            [
                [[0.75, 0.25], [0.25, 0.75]],
                [[0.1, 0.9], [0.3, 0.7]],
                [[0.5, 0.5], [0.5, 0.5]],
            ],
            dtype=torch.double,
        )
        x = v.single_plans(two)
        self.assertEqual(x["check"].tolist(), [True, False, False])
        self.assertEqual(x["pre"].tolist(), [-1, 1, 0])
        self.assertEqual(
            x["none"].tolist(), [[False, False], [True, True], [False, False]]
        )
        with self.assertRaises(ArithmeticError):
            v.single_plans(torch.zeros(2, 4, 4))

    def test_tie(self):
        two = torch.tensor([[[9 / 16, 7 / 16], [7 / 16, 9 / 16]]], dtype=torch.double)
        self.assertFalse(v.single_plans(two)["check"].item())

    def test_candidate_gate(self):
        g = {"delta": 2, "minDropTool": 1, "minDropSituation": 1}
        a = {
            "single": {"individual": g},
            "joint": {"individual": g, "pair": {"delta": 1}},
        }
        self.assertTrue(v.strict(a))
        a["joint"]["pair"]["delta"] = 0
        self.assertFalse(v.strict(a))

    def test_response_only_amendment(self):
        net = v.w.fit.network(671092)
        x = torch.arange(48, dtype=torch.double).cos().view(2, 3, 8)
        p = torch.full((2, 4), 0.25, dtype=torch.double)
        e = v.ch.Input(x, p, p * 0.5, p * 0.7, x[:, 0])
        mem = v.w.fit.ff.stream(net, e.cue)
        init = v.ch.prior(2)
        c = {
            "singleinternal": init,
            "singleinternalAlpha": torch.tensor(0.5, dtype=torch.double),
        }
        q = torch.tensor([[-1, 1, 1, -1], [-1, 1, 1, 1]], dtype=torch.double)
        z = v.snapshot(net, c, e, mem, q, torch.tensor([0, 0]), "single")
        self.assertFalse(torch.equal(z["state"][0], z["state"][1]))
        self.assertFalse(torch.equal(z["read"][0], z["read"][1]))
        self.assertEqual(z["probs"].tolist(), [[0.5, 0.5], [0.25, 0.75]])
