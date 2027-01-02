"""CHAFFINCH hand checks. No study fixture, seed or model file is used."""

import unittest

import rtm_repair_memodaydory_chaffinch as c
import torch


def t(x):
    return torch.tensor(x, dtype=torch.float64)


def hand():
    cfg = {
        "model_type": "dory2",
        "hidden_act": "relu2",
        "loop_input_mixing": True,
        "n_input_layers": 3,
        "n_recurrent_layers": 0,
        "n_output_layers": 0,
        "layer_types": ["linear_attention", "mlp", "linear_attention"],
        "linear_num_householder": 1,
        "linear_num_key_heads": 1,
        "linear_num_value_heads": 1,
        "linear_key_head_dim": 2,
        "linear_value_head_dim": 2,
        "rms_norm_eps": 1e-5,
    }
    weights = {}
    for j in (0, 1, 2):
        root = f"model.layers.{j}."
        weights[root + "norm.weight"] = t([1.1, 0.8])
        p = root + "mixer."
        if j == 1:
            weights[p + "up_proj.weight"] = t([[0.1, -0.2], [-0.3, 0.6]])
            weights[p + "down_proj.weight"] = t([[0.6, 0.4], [0.2, -0.1]])
            continue
        weights[p + "v_proj.weight"] = t([[-0.5, 0.8], [0.9, 0.1]])
        weights[p + "k_proj.weight"] = t([[0.2, 0.1], [0.5, 0.3]])
        weights[p + "q_proj.weight"] = t([[0.1, -0.4], [0.9, 0.5]])
        weights[p + "z_proj.weight"] = t([[0.7, 0.4], [0.3, -0.1]])
        weights[p + "out_proj.weight"] = t([[0.3, 0.2], [0.1, 0.6]])
        weights[p + "a_proj.weight"] = t([[0.3, 0.7]])
        weights[p + "b_proj.weight"] = t([[0.2, 0.6]])
        weights[p + "norm.weight"] = t([0.7, 0.35])
        weights[p + "dt_bias"] = t([-0.1])
        weights[p + "A_log"] = t([-1.1])
        weights[p + "conv1d.weight"] = t([[[0.4, -0.2, 0.7]]] * 6)
    x = t(
        [
            [
                [0.2, 0.7],
                [0.8, 1.2],
                [-0.2, 0.8],
                [1.1, 0.7],
                [0.7, -0.5],
                [0.4, -0.9],
                [0.2, 0.5],
                [0.6, 0.4],
                [0.3, -1.1],
                [1.1, 0.1],
            ]
        ]
    )
    return c.Dory(cfg, weights, backend=c.recurrent), x


class Chaffinch(unittest.TestCase):
    def test_signed_gate_at_exact_position(self):
        h = t([[[0, 1], [2, 3], [5, 0], [1, 2], [1, 1], [2, 4], [3, 1]]])
        snapshot = h.clone()
        step = 0.5 * torch.tanh(t([3, -4]) / (12.5 + 1e-5) ** 0.5)
        for z in (-1, 0, 1):
            out = c.write(h, z)
            expected = snapshot.clone()
            expected[0, 5] *= 1 + z * step
            torch.testing.assert_close(out, expected, rtol=0, atol=1e-15)
            self.assertTrue(c.same((h,), (snapshot,)))
        with self.assertRaises(ValueError):
            c.write(h, 2)
        with self.assertRaises(ValueError):
            c.write(h[:, :6], 1)

    def test_additivity_and_sign_pair_denominators(self):
        base = t([[2]])
        full = t([[[6]], [[0]]])
        paths = c.Paths(t([[[2]], [[2]]]), t([[[5]], [[0]]]), t([[[3]], [[1]]]), full)
        out = c.effects(base, full, paths)
        self.assertEqual(out["matrixErrorRows"], 1)
        self.assertEqual(out["historyErrorRows"], 2)
        self.assertEqual(out["interactionRows"], 1)
        self.assertEqual(out["interactionMax"], 1)
        self.assertEqual(out["interactionMean"], 0.5)
        self.assertEqual(out["signDifferenceRows"], 1)
        self.assertEqual(out["signDifferenceMax"], 6)
        self.assertEqual(out["signAsymmetryMax"], 2)
        self.assertEqual(out["signedRows"], 2)
        additive = paths._replace(history=t([[[3]], [[2]]]))
        self.assertEqual(c.effects(base, full, additive)["interactionRows"], 0)

    def test_resume_at_correct_boundary(self):
        net, x = hand()
        result = c.compare(net, x, starts=(6, 7))
        for key in ("matches", "withdrawn", "reapplied", "unchanged"):
            self.assertTrue(result[key])
        self.assertEqual(result["matrixChanged"], 2)
        self.assertEqual(result["historyChanged"], 2)
        self.assertEqual(result["byStart"]["7"]["end"], result["last"])
        self.assertLess(result["bothMax"], 1e-12)
        self.assertLess(result["noneMax"], 1e-12)
        self.assertGreater(result["byStart"]["6"]["mean"]["fullDeltaMax"], c.TOL)
        summary = c.summary([result])
        self.assertEqual(summary["byStart"], result["byStart"])
        self.assertEqual(summary["last"], result["last"])

    def test_field_mean_and_exclusive_history_control(self):
        net, x = hand()
        # A pointwise convolution ignores its stored history exactly.
        net.w["model.layers.2.mixer.conv1d.weight"][:, :, :-1].zero_()
        h0 = net.layer(x, 0)
        off, plus, minus = (c.run(net, h0, z) for z in (0, 1, -1))
        paths = [c.replace(net, off, on) for on in (plus, minus)]
        for path in paths:
            self.assertTrue(c.same((path.matrix, path.history), (path.both, path.none)))
        by_start, _ = c.readouts(off, (plus, minus), paths, (6,))
        actual = by_start["6"]["mean"]
        norms = [
            c.maxabs(branch.full[:, 6:9].mean(1) - off.full[:, 6:9].mean(1))
            for branch in (plus, minus)
        ]
        self.assertEqual(actual["fullDeltaMax"], max(norms))
        self.assertEqual(actual["historyDeltaRows"], 0)
        self.assertEqual(actual["matrixErrorRows"], 0)
        self.assertEqual(actual["interactionRows"], 0)
        with self.assertRaises(ValueError):
            c.readouts(off, (plus, minus), paths, (8,))

    def test_unmatched_suffix_rejected(self):
        net, x = hand()
        plain = c.run(net, x, 0)
        edited = c.run(net, x, 1)
        wrong = edited.mlp.clone()
        wrong[:, 6] += 0.1
        with self.assertRaises(ArithmeticError):
            c.replace(net, plain, edited._replace(mlp=wrong))


if __name__ == "__main__":
    unittest.main()
