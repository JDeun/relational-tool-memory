import unittest

import rtm_repair_memodaydory_codling as c
import torch


def hand_net():
    """One scalar head, hand-set projections and no trained parameters."""
    cfg = {
        "model_type": "dory2",
        "hidden_act": "relu2",
        "n_input_layers": 3,
        "n_recurrent_layers": 0,
        "n_output_layers": 0,
        "loop_input_mixing": True,
        "layer_types": ["linear_attention", "mlp", "linear_attention"],
        "rms_norm_eps": 0.01,
        "linear_num_householder": 1,
        "linear_num_value_heads": 1,
        "linear_value_head_dim": 1,
        "linear_num_key_heads": 1,
        "linear_key_head_dim": 1,
    }
    eye = torch.eye(8, dtype=torch.float64)
    weights = {
        "model.layers.1.norm.weight": eye.sum(0),
        "model.layers.1.mixer.up_proj.weight": eye[2:3],
        "model.layers.1.mixer.down_proj.weight": eye[3:4].T,
        c.LAYER + "norm.weight": eye.sum(0),
        c.MIX + "norm.weight": eye.new_ones(1),
        c.MIX + "conv1d.weight": eye.new_tensor(
            [[[0.2, 1.0]], [[0.0, 1.0]], [[0.0, 1.0]]]
        ),
        c.MIX + "A_log": eye.new_zeros(1),
        c.MIX + "dt_bias": eye.new_zeros(1),
        c.MIX + "out_proj.weight": eye[4:5].T,
    }
    for name, j in zip(c.NAMES, (0, 1, 1, 5, 5, 2), strict=True):
        weights[name + ".weight"] = eye[j : j + 1]
    return c.Dory(cfg, weights, backend=c.recurrent)


class CodlingTest(unittest.TestCase):
    def setUp(self):
        self.net = hand_net()
        self.fields = torch.tensor(
            [
                [
                    [1, 1, 1, 0, 0, 0, 0, 0],
                    [-1, 1, 1, 0, 0, 0, 0, 0],
                    [0, 1, 1, 0, 0, 0, 0, 0],
                ]
            ],
            dtype=torch.float64,
        )

    def test_shared_projections_and_causal_order(self):
        fields = self.fields.clone()
        prepared = c.prepare(self.net, fields)
        self.assertEqual(len(prepared.columns), 6)
        direct = c.native(self.net, fields, 0)
        shared = c.finish(self.net, prepared.select([0, 2]))
        torch.testing.assert_close(shared, direct, rtol=0, atol=1e-12)
        late = self.net.layer(self.net.layer(fields, 1), 2)
        self.assertTrue(c.same(late[:, 0], direct[:, 0]))
        self.assertGreater(float((late[:, 2] - direct[:, 1]).abs().max()), 1e-6)
        self.assertTrue(c.same(self.fields, fields))

    def test_revision_restarts_causal_suffix(self):
        finish = c.prepare(self.net, self.fields[:, [2]])
        x = c.revise(self.net, self.fields[:, [0]], finish)
        edited = c.revise(self.net, self.fields[:, [1]], finish)
        undo = c.revise(self.net, self.fields[:, [0]], finish)
        self.assertTrue(c.same(x, undo))
        torch.testing.assert_close(
            edited, c.native(self.net, self.fields, 1), rtol=0, atol=1e-12
        )
        self.assertGreater(float((x[:, 1] - edited[:, 1]).abs().max()), 1e-6)
        with self.assertRaises(ValueError):
            c.revise(self.net, self.fields, finish)

    def test_per_mode_counts(self):
        summary = c.pool(c.verify(self.net, self.fields))
        self.assertTrue(summary["shared_and_edits_pass"])
        self.assertTrue(summary["late_counterexample"])
        self.assertEqual(summary["checks"]["shared"]["cases"], 2)
        self.assertEqual(summary["checks"]["stale"]["finish_different"], 2)
        self.assertEqual(summary["exact_undo_cases"], 2)

    def test_tolerance_and_bit_identity(self):
        zero = torch.zeros_like(self.fields[:, :2])
        self.assertFalse(c.same(zero, -zero))
        self.assertEqual(c.errors(zero, zero + c.TOL)["different"], 0)
        with self.assertRaises(ArithmeticError):
            c.errors(zero, zero + float("inf"))

    def test_alternative_costs(self):
        self.assertEqual(c.cost(1, 0, 0)["dense_macs"], 208)
        self.assertEqual(c.cost(0, 1, 0)["dense_macs"], 576)
        self.assertEqual(c.cost(0, 0, 1)["dense_macs"], 64)
        self.assertEqual(c.cost(0, 0, 2)["householder_head_updates"], 24)
        self.assertEqual(
            c.ledger()["retained_alternatives"][
                "projected_finish_plus_both_l0_sources"
            ]["bytes"],
            768,
        )


if __name__ == "__main__":
    unittest.main()
