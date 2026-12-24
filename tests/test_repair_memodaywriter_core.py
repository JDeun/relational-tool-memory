import unittest

import torch
from rtm_repair_memodaywriter_core import adjust, fit, init, move, read


class Block(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.post_attention_layernorm = torch.nn.Identity()
        self.mlp = torch.nn.Tanh()


class TestCore(unittest.TestCase):
    def setUp(self):
        r = torch.Generator().manual_seed(29)
        self.x = torch.randn((2, 2, 16, 8), generator=r)
        self.s = torch.arange(-4.0, 5.0).reshape(9, 1, 1, 1) / 4
        self.head = {
            k + "_" + f: torch.ones((16, 8))
            if f in ("sd", "w")
            else torch.zeros((16, 8))
            if f == "loc"
            else torch.zeros(16)
            for f in ("sd", "loc", "w", "bias")
            for k in ("avgX", "avgZ")
        }
        self.z = self.x + self.x.tanh()

    def test_swap_and_neutral(self):
        x, s, h = self.x, self.s, self.head
        a, b, v, u = init(8, "cpu")
        params = a, b, v + 0.3, u - 0.1
        delta = move(x, s, h, adjust(x, s, h, params))
        self.assertEqual(delta[4].abs().max(), 0)
        torch.testing.assert_close(
            delta, move(x.flip(0), -s, h, adjust(x.flip(0), -s, h, params))
        )
        self.assertFalse(torch.equal(delta[6] * 2, delta[8]))
        for arm in range(8):
            pred, _, _ = read(Block(), False, arm, x, self.z, s, h, params)
            self.assertEqual(pred.shape, (9, 2, 16))
            torch.testing.assert_close(
                pred,
                read(Block(), False, arm, x.flip(0), self.z.flip(0), -s, h, params)[0],
            )

    def test_matched_training(self):
        for arm in (0, 3, 4):
            out = fit(
                Block(),
                False,
                arm,
                self.x,
                self.z,
                self.head,
                self.s,
                torch.zeros((9, 2, 16)),
                steps=3,
            )
            self.assertGreater(float(out["U"].abs().sum()), 0)
            self.assertTrue((out["grad"] > 0).all())
            self.assertLess(out["loss"][-1, 0], out["loss"][0, 0])

    def test_bad_base(self):
        with self.assertRaises(ValueError):
            fit(torch.nn.Linear(2, 2), False, 0, None, None, None, None, None)
