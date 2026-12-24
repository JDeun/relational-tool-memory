"""Exercise the two-direction implementation without a checkpoint."""

import unittest
from types import SimpleNamespace

import numpy as np
from rtm_repair_memodayoddbatch_score import evaluate
from test_repair_memodayoddbatch_audit import example

try:
    import torch
except ImportError:
    torch = None


class SignedBatch(unittest.TestCase):
    def test_joint_times(self):
        raw, _, grid = example()
        saved = {**raw, **{k: np.stack([raw[k], raw[k]]) for k in ("ns", "scores")}}
        saved["scores"][1, 2, 0, 7, 6, 0] = -1e-7
        result = evaluate(saved, np.stack([grid, grid]))
        np.testing.assert_array_equal(result["direct"], [True, False])
        np.testing.assert_array_equal(
            result["saves"], [[True, False, False, True], [False] * 4]
        )
        self.assertEqual(result["flips"][1, 6], 1)
        self.assertFalse(result["restored"][1])

    @unittest.skipIf(torch is None, "CPU torch unavailable")
    def test_shared_nonlinear_terms(self):
        from rtm_repair_memodayconfirmradius_layer import both
        from rtm_repair_memodayoddbatch_layer import packed

        g = torch.Generator().manual_seed(1702)

        def rand(*size):
            return torch.randn(*size, generator=g) * 0.3

        block = SimpleNamespace(
            mlp=torch.tanh,
            post_attention_layernorm=torch.sin,
            pre_feedforward_layernorm=torch.cos,
            post_feedforward_layernorm=torch.sigmoid,
        )
        x, z = rand(2, 16, 8), rand(2, 16, 8)
        bank = [
            [rand(8, 4), rand(8, 4), rand(8, 4), rand(4, 8), rand(4, 8)]
            for _ in range(3)
        ]
        head = {}
        for key in ("avgX_", "avgZ_"):
            head.update(
                {
                    key + "loc": rand(16, 8),
                    key + "sd": 1 + rand(16, 8).abs(),
                    key + "w": rand(16, 8),
                    key + "bias": rand(16),
                }
            )
        mask = (torch.arange(16) % 3 == 1)[:, None]
        for gemma, arm, tick in np.ndindex(2, 4, 3):
            args = (
                block,
                bool(gemma),
                x,
                z,
                head,
                bank,
                arm,
                torch.tensor(2.0 * (tick - 1)),
                tick != 1,
                mask,
            )
            torch.testing.assert_close(packed(*args), both(*args), atol=1e-6, rtol=0)


if __name__ == "__main__":
    unittest.main()
