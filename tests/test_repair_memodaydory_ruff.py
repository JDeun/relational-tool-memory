"""Hand calculations without study seeds or generated inputs."""

import math
import unittest

import rtm_repair_memodaydory_ruff as r
import torch


class Trace:
    """A pointwise MLP and an optional cumulative contribution."""

    def __init__(self, cumulative):
        self.c = {"linear_conv_kernel_dim": 2}
        self.w = {"model.layers.2.mixer.conv1d.weight": torch.ones(1, 1, 2)}
        self.cumulative = cumulative
        self.calls = []

    def layer(self, x, i):
        self.calls.append((i, x.size(1)))
        if i == 1:
            return 3 * x
        if i == 2:
            return x + x.cumsum(1) if self.cumulative else x
        raise AssertionError("wrong layer")


def sequence():
    return torch.tensor(
        [[[2.0, 1.0], [1.0, 3.0], [0.0, 1.0], [1.0, 2.0], [2.0, 1.0], [2.0, 0.0]]],
        dtype=torch.float64,
    )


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
        "linear_num_value_heads": 1,
        "linear_value_head_dim": 2,
        "linear_num_key_heads": 1,
        "linear_key_head_dim": 1,
        "linear_conv_kernel_dim": 2,
        "rms_norm_eps": 1e-5,
    }
    weights = {
        "1.norm.weight": [1.0, 1.0],
        "1.mixer.up_proj.weight": [[0.5, -0.3], [0.2, 0.6]],
        "1.mixer.down_proj.weight": [[0.2, 0.0], [0.1, 0.4]],
        "2.norm.weight": [1.0, 1.0],
        "2.mixer.v_proj.weight": [[1.0, 0.15], [0.25, 0.9]],
        "2.mixer.k_proj.weight": [[0.1, 0.6]],
        "2.mixer.q_proj.weight": [[0.2, 0.3]],
        "2.mixer.b_proj.weight": [[0.1, 0.1]],
        "2.mixer.z_proj.weight": [[0.5, 0.2], [0.3, 0.8]],
        "2.mixer.a_proj.weight": [[-0.2, 0.1]],
        "2.mixer.A_log": [-1.0],
        "2.mixer.dt_bias": [0.1],
        "2.mixer.conv1d.weight": [[[0.3, 0.6]]] * 4,
        "2.mixer.norm.weight": [1.0, 1.0],
        "2.mixer.out_proj.weight": [[0.9, 0.1], [0.2, 0.7]],
    }
    return r.Dory(
        cfg,
        {
            "model.layers." + k: torch.tensor(v, dtype=torch.float64)
            for k, v in weights.items()
        },
        backend=r.recurrent,
    )


class Ruff(unittest.TestCase):
    def test_gate_and_scope(self):
        x = sequence()
        z = r.intervene(x, 1)
        rms = math.sqrt(2.5 + 1e-5)
        self.assertAlmostEqual(float(z[0, 1, 0]), 1 + 0.5 * math.tanh(1 / rms))
        self.assertAlmostEqual(float(z[0, 1, 1]), 3 * (1 + 0.5 * math.tanh(-2 / rms)))
        self.assertTrue(torch.equal(x, sequence()))
        self.assertTrue(torch.equal(z[:, 2:], x[:, 2:]))
        self.assertTrue(torch.equal(z[:, 0], x[:, 0]))
        for p in (0, 5):
            with self.assertRaises(ValueError):
                r.intervene(x, p)

    def test_mlp_correction_repairs_residual_only(self):
        x = sequence()
        delta = float((r.intervene(x, 1) - x).abs().max())
        net = Trace(False)
        v = r.compare(net, x, 1)
        self.assertEqual(net.calls.count((1, 1)), 1)
        self.assertAlmostEqual(v["original"]["atWriteMax"], 3 * delta)
        self.assertAlmostEqual(v["addWrite"]["atWriteMax"], 2 * delta)
        self.assertEqual(v["addMlp"]["first"], {"none": 1})
        self.assertEqual(v["addMlp"]["matchingSequences"], 1)
        self.assertLessEqual(v["addMlp"]["maxError"], r.TOL)

    def test_cumulative_change_beyond_window(self):
        x = sequence()
        delta = float((r.intervene(x, 1) - x).abs().max())
        row = r.compare(Trace(True), x, 1)
        for arm, mul in zip(r.ARMS, (6, 5, 3), strict=True):
            d = row[arm]
            self.assertAlmostEqual(d["atWriteMax"], mul * delta)
            self.assertEqual(d["changedRows"], 5)
            self.assertEqual(d["later"]["different"], 4)
            self.assertEqual(d["outsideWindow"]["different"], 3)
            self.assertEqual(d["fartherThanWidth"]["different"], 2)
            self.assertEqual(d["first"], {"1": 1})
            self.assertAlmostEqual(d["lastMax"], 3 * delta)
        self.assertTrue(row["sameWindowInputs"])

    def test_identity_and_no_more_distant_rows(self):
        x = sequence()
        x[:, 4] = x[:, 3]
        row = r.compare(Trace(True), x, 4)
        self.assertEqual(row["writeChanged"], 0)
        self.assertEqual(row["original"]["first"], {"none": 1})
        self.assertEqual(row["addWrite"]["outsideWindow"]["available"], 0)
        self.assertEqual(row["addMlp"]["fartherThanWidth"]["maxError"], 0)
        z = r.summary([row, r.compare(Trace(True), sequence(), 1)])
        self.assertEqual(z["original"]["first"], {"1": 1, "none": 1})
        self.assertEqual(z["addMlp"]["rowsByIndex"], [0, 1, 1, 1, 1, 1])
        self.assertEqual(z["totalRows"], 12)

    def test_strict_absolute_tolerance(self):
        d = r.report(
            torch.tensor([[0.0, r.TOL, 2 * r.TOL, 0.0]], dtype=torch.float64), 1, 2
        )
        self.assertEqual(d["first"], {"2": 1})
        self.assertEqual(d["changedRows"], 1)
        self.assertEqual(d["atWrite"], 0)

    def test_hand_dory(self):
        row = r.compare(hand(), sequence(), 1)
        self.assertEqual(row["mlpChanged"], 1)
        self.assertLessEqual(row["mlpReplayMax"], r.TOL)
        for arm in r.ARMS:
            self.assertEqual(row[arm]["prefixChanged"], 0)
            self.assertEqual(row[arm]["last"], 1)
            self.assertEqual(row[arm]["fartherThanWidth"]["different"], 2)


if __name__ == "__main__":
    unittest.main()
