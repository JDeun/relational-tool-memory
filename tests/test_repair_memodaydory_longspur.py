"""Independent hand checks of grouped slicing and normalization."""

import unittest

import rtm_repair_memodaydory_longspur as s
import torch


def t(values):
    return torch.tensor(values, dtype=torch.float64)


def hand():
    cfg = {
        "model_type": "dory2",
        "hidden_act": "relu2",
        "loop_input_mixing": True,
        "n_input_layers": 1,
        "n_output_layers": 0,
        "n_recurrent_layers": 0,
        "layer_types": ["linear_attention"],
        "rms_norm_eps": 1e-5,
        "linear_num_householder": 2,
        "linear_num_key_heads": 2,
        "linear_num_value_heads": 4,
        "linear_key_head_dim": 1,
        "linear_value_head_dim": 1,
    }
    a = t([[0.2, 0.7], [-0.1, 0.6], [0.5, -0.1], [0.3, 0.4]])
    b = t([[0.6, -0.3], [0.1, 0.8], [0.2, 0.3], [0.5, -0.6]])
    weights = {
        s.ROOT + "norm.weight": t([0.9, 1.1]),
        s.P + "v_proj.weight": torch.cat((a, b)),
        s.P + "k_proj.weight": b,
        s.P + "q_proj.weight": a[:2],
        s.P + "a_proj.weight": a,
        s.P + "b_proj.weight": torch.cat((b, a)),
        s.P + "z_proj.weight": a.flip(0),
        s.P + "z_proj.bias": t([0.1, 0.2, 0.3, 0.4]),
        s.P + "conv1d.weight": t([[[0.1, 0.9]]] * 14),
        s.P + "norm.weight": t([1.2, 1.0, 0.9, 0.5]),
        s.P + "dt_bias": t([0.1, 0.2, 0.1, 0.5]),
        s.P + "A_log": t([-0.6, 0.2, -0.3, -0.1]),
        s.OUT + ".weight": b.T,
        s.OUT + ".bias": t([1.3, 0.1]),
    }
    x = torch.cat((a, b, b.flip(0), a[:1]))
    return s.Dory(cfg, weights, backend=s.recurrent), torch.stack((x, x.flip(0)))


class Longspur(unittest.TestCase):
    def test_indices_interleave_updates(self):
        net, _ = hand()
        ix = s.indices(net.c, 1)
        self.assertEqual(ix["a"].tolist(), [2, 3])
        self.assertEqual(ix["v"].tolist(), [2, 3, 6, 7])
        self.assertEqual(ix["b"].tolist(), [2, 3, 6, 7])
        self.assertEqual(ix["conv"].tolist(), [2, 3, 6, 7, 9, 11, 13])
        cfg = dict(
            net.c,
            linear_num_householder=3,
            linear_value_head_dim=2,
            linear_key_head_dim=2,
        )
        ix = s.indices(cfg, 0)
        self.assertEqual(ix["v"].tolist(), [0, 1, 2, 3, 8, 9, 10, 11, 16, 17, 18, 19])
        self.assertEqual(ix["k"].tolist(), [0, 1, 4, 5, 8, 9])
        self.assertEqual(ix["q"].tolist(), [0, 1])
        with self.assertRaises(ValueError):
            s.indices(cfg, 2)

    def test_weights_columns_and_ledger(self):
        net, _ = hand()
        small, _ = s.restrict(net, 1)
        self.assertTrue(
            torch.equal(small.w[s.OUT + ".weight"], net.w[s.OUT + ".weight"][:, 2:])
        )
        self.assertEqual(small.w[s.P + "z_proj.bias"].tolist(), [0.3, 0.4])
        self.assertNotIn(s.OUT + ".bias", small.w)
        full, part = s.ledger(net), s.ledger(small)
        for name in ("matrix", "history", "projectionWeights", "convolutionWeights"):
            self.assertEqual(full[name], 2 * part[name])
        self.assertEqual(part["matrix"], 2)
        self.assertEqual(part["history"], 7)

    def test_gdp_changes_only_selected_values(self):
        q = t([0.8, 0.5]).reshape(1, 1, 2, 1).repeat(1, 13, 1, 1)
        keys = q.unsqueeze(2).repeat(1, 1, 2, 1, 1)
        values = t([0.6, 0.4, 0.3, 0.2]).reshape(1, 1, 1, 4, 1).repeat(1, 13, 2, 1, 1)
        values[:, 2, -1] += 0.25
        values[:, 8, -1] -= 0.3
        decay = q.new_full((1, 13, 4), -0.1)
        gains = q.new_full((1, 13, 2, 4), 0.5)
        x = (q, keys, values, decay, gains)
        old = s.recurrent(*x)
        new = s.intervene(s.recurrent, *x, -1, torch.tensor([2]))
        self.assertTrue(torch.equal(old[:, :, :2], new[:, :, :2]))
        self.assertTrue(torch.equal(old[:, :, 3], new[:, :, 3]))
        self.assertTrue(torch.equal(old[:, :5], new[:, :5]))
        self.assertFalse(torch.equal(old[:, 8:, 2], new[:, 8:, 2]))

    def test_group_and_single_head(self):
        net, x = hand()
        group = s.compare(net, x, 1)
        single = s.compare(net, x, 0, 1)
        out = s.summary([group, single])
        self.assertTrue(out["matches"] and out["withdrawn"] and out["reapplied"])
        self.assertLess(out["maxError"], 1e-12)
        self.assertEqual(out["errors"]["untouchedGroups"], 0)
        self.assertEqual(out["signedRows"], 8)
        self.assertGreater(out["single"]["wrong"], 0)
        self.assertGreater(out["single"]["otherChanged"], 0)
        self.assertGreater(out["signChanged"], 0)


if __name__ == "__main__":
    unittest.main()
