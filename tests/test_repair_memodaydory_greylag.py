"""Small analytic checks, independent of all study seeds and generated rows."""

import math
import unittest

import rtm_repair_memodaydory_greylag as g
import torch


def hand(scale=1.0, direction=1.0):
    cfg = {
        "n_input_layers": 2,
        "n_recurrent_layers": 0,
        "n_output_layers": 0,
        "model_type": "dory2",
        "hidden_act": "relu2",
        "loop_input_mixing": True,
        "layer_types": ["linear_attention", "mlp"],
        "rms_norm_eps": 0.5,
    }
    key = "model.layers.1."
    weights = {
        key + "norm.weight": torch.tensor([scale, 3], dtype=g.F),
        key + "mixer.up_proj.weight": torch.tensor([[1, 0]], dtype=g.F),
        key + "mixer.down_proj.weight": torch.tensor([[direction], [0]], dtype=g.F),
    }
    return g.Dory(cfg, weights), torch.tensor([1, 0], dtype=g.F)


class Greylag(unittest.TestCase):
    def test_two_signs_and_replay(self):
        net, read = hand(scale=2)
        h = torch.tensor([[[2, 0]] * 3 + [[0, 0]] * 3 + [[1, 2]]], dtype=g.F)
        saved = h.clone()
        x, d = h[:, 6:], h[:, 0] / 2
        expected = torch.tensor([[2 + 16 / 4.5], [0]], dtype=g.F)
        params = g.coefficients(net, read)
        for formula in (g.expanded, g.folded):
            z = formula(x, d, read, params, (1, -1))
            torch.testing.assert_close(z, expected, rtol=0, atol=1e-12)
        z = g.check(net, h, read)
        self.assertTrue(z["directTie"] and z["restoredAndReapplied"])
        self.assertEqual(z["oppositeAnswers"], 1)
        self.assertEqual(z["nonadditiveRows"], 1)
        self.assertAlmostEqual(z["nonadditiveMax"], abs(2 + 16 / 4.5 - 2 * (1 + 4 / 3)))
        self.assertTrue(g.identical(h, saved))

    def test_freezing_norm_can_flip_answer(self):
        net, read = hand(direction=-1)
        x = torch.tensor([[[1, 0]]], dtype=g.F)
        # x+d=(2,0), so the true denominator squared is 2.5, not 1.
        args = (x, x[:, 0], read, g.coefficients(net, read), (1,))
        self.assertAlmostEqual(float(g.expanded(*args)[0, 0]), 0.4)
        self.assertAlmostEqual(float(g.expanded(*args, freeze_norm=True)[0, 0]), -2)

    def test_per_token_relu_and_nontrivial_linear_read(self):
        net, _ = hand()
        read = torch.tensor([1, 1], dtype=g.F) / math.sqrt(2)
        x = torch.tensor([[[1, 0], [-1, 0]]], dtype=g.F)
        # ReLU squared contributes one on the positive row only, residuals cancel.
        z = g.expanded(
            x, torch.zeros_like(x[:, 0]), read, g.coefficients(net, read), (1, -1)
        )
        torch.testing.assert_close(z, torch.full_like(z, 0.5 / math.sqrt(2)))

    def test_channel_counts(self):
        a, b = g.ledger(4, 1), g.ledger(4, 2)
        self.assertEqual(a["nativeFull"]["upInputRows"], 10)
        self.assertEqual(b["nativeToken"]["downHiddenCoordinates"], 64)
        self.assertEqual(b["tokenFolded"]["downHiddenCoordinates"], 0)
        self.assertEqual(b["tokenFolded"]["upInputRows"], 8)
        self.assertEqual(a["split"]["upInputRows"], b["split"]["upInputRows"])
        self.assertEqual(b["split"]["upInputRows"], 5)
        self.assertEqual(b["split"]["vectorScratchBytes"], 3 * 13 * 8)
        self.assertEqual(a["split"]["vectorScratchBytes"], 2 * 13 * 8)
        with self.assertRaises(ValueError):
            g.ledger(2, 3)

    def test_summary(self):
        first = {"rows": 2, "splitMaxError": 1e-14, "directTie": True}
        second = {"rows": 3, "splitMaxError": 3e-12, "directTie": False}
        self.assertEqual(
            g.combine([first, second]),
            {"rows": 5, "splitMaxError": 3e-12, "directTie": False},
        )


if __name__ == "__main__":
    unittest.main()
