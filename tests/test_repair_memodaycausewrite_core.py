import unittest

import numpy as np
import torch
from rtm_repair_memodaycausewrite_core import evaluate, fit, init, shift
from rtm_repair_memodaycausewrite_pack import pack
from test_repair_memodaywriter_layer import Fake


class Parity(unittest.TestCase):
    def test_symmetry(self):
        rng = np.random.default_rng(962001)
        x = torch.tensor(rng.normal(size=(2, 2, 16, 8)), dtype=torch.float32)
        head = {
            k + "_" + name: torch.ones(16, 8) * v if name != "bias" else torch.zeros(16)
            for k in ("avgX", "avgZ")
            for name, v in zip(
                ("loc", "sd", "w", "bias"), (0.0, 1.0, 0.2, 0.0), strict=True
            )
        }
        s = torch.arange(-1.0, 2.0).view(3, 1, 1, 1)
        a, b, c, v, u = init(8, "cpu")
        weights = (a, b, c, v + 0.1, u + 0.05)
        delta, _ = shift(x, s, head, weights)
        self.assertFalse(delta[1].any())
        self.assertGreater((delta[0] + delta[-1]).abs().max(), 0.0)
        for gemma in (True, False):
            block = Fake(gemma)
            block.requires_grad_(False)
            for arm in range(10):
                y = evaluate(block, gemma, arm, x, x, s, head, weights)[0]
                rev = evaluate(
                    block, gemma, arm, x.flip(0), x.flip(0), -s, head, weights
                )[0]
                torch.testing.assert_close(y, rev)
            for arm in (0, 3, 4):
                raw = fit(
                    block, gemma, arm, x, x, head, s[::2], torch.ones(2, 2, 16), steps=4
                )
                self.assertEqual(raw["loss"].shape, (5, 3))
                self.assertTrue(torch.isfinite(raw["loss"]).all())
                self.assertGreater(raw["U"].abs().sum(), 0)

    def test_preserve_bits(self):
        x = np.zeros((2, 96, 16, 4), np.float32)
        x[1, 0, 0, 0] = -0.0
        rows, idx = pack(x)
        self.assertEqual(len(rows), 2)
        np.testing.assert_array_equal(rows[idx].view(np.uint32), x.view(np.uint32))
