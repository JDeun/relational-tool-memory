"""Hand-built two-dimensional cases, independent of all study fixtures."""

import unittest

import rtm_repair_memodaydory_swamphen as s
import torch


def hand():
    cfg = {
        "model_type": "dory2",
        "n_input_layers": 3,
        "n_output_layers": 0,
        "n_recurrent_layers": 0,
        "hidden_act": "relu2",
        "loop_input_mixing": True,
        "layer_types": ["linear_attention", "mlp", "linear_attention"],
        "linear_num_householder": 1,
        "linear_num_value_heads": 1,
        "linear_value_head_dim": 2,
        "linear_num_key_heads": 1,
        "linear_key_head_dim": 1,
        "rms_norm_eps": 1e-5,
    }
    w = {}

    def t(values):
        return torch.tensor(values, dtype=torch.float64)

    for i in (0, 1, 2):
        layer = f"model.layers.{i}."
        w[layer + "norm.weight"] = t([1.1, 0.9])
        p = layer + "mixer."
        if i == 1:
            w[p + "up_proj.weight"] = t([[0.5, -1.0], [0.3, 0.4]])
            w[p + "down_proj.weight"] = t([[0.12, 0.1], [-0.09, 0.6]])
            continue
        w[p + "v_proj.weight"] = t([[0.1, 0.7], [1.0, 0.15]])
        w[p + "k_proj.weight"] = t([[0.5, 0.13]])
        w[p + "q_proj.weight"] = t([[0.45, 0.12]])
        w[p + "b_proj.weight"] = t([[0.4, 0.2]])
        w[p + "a_proj.weight"] = t([[0.6, 0.7]])
        w[p + "z_proj.weight"] = t([[0.35, 0.11], [0.8, 0.2]])
        w[p + "A_log"] = t([-0.8])
        w[p + "dt_bias"] = t([0.1])
        w[p + "norm.weight"] = t([0.4, 0.25])
        w[p + "out_proj.weight"] = t([[0.3, 0.45], [0.1, 0.4]])
        w[p + "conv1d.weight"] = t([[[0.2, 0.3, 0.8]]] * 4)
    x = t([[[1.0, -0.1], [0.8, 0.5], [1.0, 0.5], [0.7, -0.4], [0.5, 0.6]]])
    return s.Dory(cfg, w, backend=s.recurrent), x


class Swamphen(unittest.TestCase):
    def test_gate_direction_and_scope(self):
        net, x = hand()
        off = s.full(net, x, 1, False)[0]
        on = s.full(net, x, 1, True)[0]
        first = off[:, 0]
        expected = off[:, 1] * (
            1 + 0.5 * torch.tanh(first / (first.square().sum() / 2 + 1e-5).sqrt())
        )
        torch.testing.assert_close(on[:, 1], expected)
        self.assertTrue(s.same((off[:, 0], off[:, 2:]), (on[:, 0], on[:, 2:])))

    def test_multiple_continuations_and_bounded_history(self):
        net, x = hand()
        a, mem = s.advance(net, x[:, :1])
        self.assertEqual(mem.history.shape, (1, 1, 4))
        b, mem = s.advance(net, x[:, 1:4], mem)
        self.assertEqual(mem.history.shape, (1, 2, 4))
        self.assertEqual(mem.history.untyped_storage().nbytes(), 2 * 4 * 8)
        c, last = s.advance(net, x[:, 4:], mem)
        all_at_once, ref = s.advance(net, x)
        self.assertEqual(last.matrix.shape, (1, 1, 1, 2))
        torch.testing.assert_close(
            torch.cat([a, b, c], 1), net.layer(x, 2), rtol=0, atol=1e-12
        )
        torch.testing.assert_close(all_at_once, net.layer(x, 2), rtol=0, atol=1e-12)
        for x, y in zip(last, ref, strict=True):
            torch.testing.assert_close(x, y, rtol=0, atol=1e-12)

    def test_repeated_key_heads_and_multiple_updates(self):
        net, x = hand()
        net.c.update(
            linear_num_householder=2, linear_num_value_heads=2, linear_value_head_dim=1
        )
        p = "model.layers.2.mixer."
        for name, nrows in (
            ("v_proj.weight", 4),
            ("k_proj.weight", 2),
            ("b_proj.weight", 4),
            ("a_proj.weight", 2),
        ):
            net.w[p + name] = (
                torch.arange(1, nrows * 2 + 1, dtype=x.dtype).reshape(nrows, 2) / 10
            )
        net.w[p + "A_log"] = x.new_tensor([-0.2, -0.6])
        net.w[p + "dt_bias"] = x.new_tensor([0.3, 0.4])
        net.w[p + "conv1d.weight"] = net.w[p + "conv1d.weight"][:1].repeat(7, 1, 1)
        x = torch.cat([x, x.flip(1)])
        a, state = s.advance(net, x[:, :2])
        b, _ = s.advance(net, x[:, 2:], state)
        self.assertEqual(state.matrix.shape, (2, 2, 1, 1))
        self.assertEqual(state.history.shape, (2, 2, 7))
        torch.testing.assert_close(
            torch.cat((a, b), 1), net.layer(x, 2), rtol=0, atol=1e-12
        )

    def test_fork_preservation_and_row_counts(self):
        net, x = hand()
        a = s.compare(net, x, 1)
        b = s.compare(net, x, 3)
        for r in (a, b):
            self.assertTrue(
                r["matches"]
                and r["forkUnchanged"]
                and r["withdrawn"]
                and r["reapplied"]
            )
            self.assertEqual(r["lastBeforeAttention"], 0)
            self.assertEqual(r["lastChanged"], 1)
            self.assertEqual(r["changedLayer1Rows"], 1)
            self.assertEqual(r["ledger"]["twoFullRows"], [10, 10, 10])
        self.assertEqual(a["ledger"]["sharedRows"], [5, 6, 9])
        self.assertEqual(b["ledger"]["savedRows"], [5, 4, 3])
        self.assertEqual(a["ledger"]["attentionState"], 6)
        self.assertEqual(b["ledger"]["attentionState"], 10)
        self.assertEqual(b["ledger"]["forkElements"], 10 + 4 + 2)
        self.assertEqual(s.summary([a, b])["lastChanged"], 2)

    def test_omitting_either_history_is_detectable(self):
        net, x = hand()
        _, state = s.advance(net, x[:, :3])
        y, _ = s.advance(net, x[:, 3:], state)
        for corrupt in (
            s.Memory(torch.zeros_like(state.matrix), state.history),
            s.Memory(state.matrix, state.history[:, :0]),
        ):
            other, _ = s.advance(net, x[:, 3:], corrupt)
            self.assertGreater(s.maxabs(y - other), s.TOL)
        for p in (0, 4):
            with self.assertRaises(ValueError):
                s.prepare(net, x, p)


if __name__ == "__main__":
    unittest.main()
