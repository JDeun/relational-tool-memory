import json
import math
import unittest

import rtm_repair_memodaydory_murrelet as m
import torch


def hand_net():
    eye = torch.eye(8, dtype=m.D)
    cfg = {
        "model_type": "dory2",
        "hidden_act": "relu2",
        "n_input_layers": 2,
        "n_recurrent_layers": 0,
        "n_output_layers": 0,
        "loop_input_mixing": True,
        "layer_types": ["mlp", "mlp"],
        "rms_norm_eps": 1e-4,
    }
    w = {}
    for i in (0, 1):
        key = f"model.layers.{i}."
        w[key + "norm.weight"] = eye.sum(0)
        w[key + "mixer.up_proj.weight"] = eye[:2]
        w[key + "mixer.down_proj.weight"] = eye[:2].T / 8
    w[m.DOWN + ".bias"] = eye[0] / 16
    return m.Dory(cfg, w)


def hand_episode():
    order = torch.tensor([[1, -1], [-1, 1], [1, 1], [-1, -1]])
    x = torch.zeros(4, 2, 8, dtype=m.D)
    x[:, :, 0] = order * 2
    x[:, :, 1] = torch.tensor([[1, 0], [0, 1], [1, 0], [0, 1]])
    v = m.b.Visible(x, torch.tensor([0, 0, 1, 2]), torch.tensor([0, 1, 0, 1]))
    return m.b.Episode(v, order, torch.tensor([0, 1, 1, 0]), torch.tensor([0, 1, 0, 1]))


class MurreletTest(unittest.TestCase):
    def test_conditional_means(self):
        x = torch.tensor([[2, 0], [4, 0], [-1, 1]], dtype=m.D)
        y = torch.tensor([1, 1, -1])
        self.assertEqual(m.coefficient(x, y).tolist(), [2, -0.5])
        with self.assertRaises(ValueError):
            m.coefficient(x, y.abs())

    def test_distinct_orders_and_lossless_backup(self):
        x = torch.tensor([[[0, 1], [2, 5]]], dtype=m.D)
        axis = torch.tensor([1, 0], dtype=m.D)
        q = torch.tensor([[0, 0.5, 1]], dtype=m.D)
        feats = m.features(x, x, q, axis, axis)
        self.assertAlmostEqual(float(feats.values["internal"][0, 1]), math.tanh(2) / 2)
        self.assertAlmostEqual(float(feats.values["mixFirst"][0, 1]), math.tanh(1))
        state = m.write(feats, "internal", 2)
        self.assertEqual(state[0, :, 1].tolist(), [1, 3, 5])
        self.assertAlmostEqual(float(state[0, 1, 0]), math.tanh(2))
        self.assertTrue(
            m.same(m.restore(state, feats.original[..., 0]), feats.original)
        )
        self.assertTrue(m.same(m.write(feats, "unwritten", 1), feats.original))
        self.assertFalse(m.same(torch.tensor([-0.0]), torch.tensor([0.0])))

    def test_correction_and_fold(self):
        sample = hand_episode()
        net = hand_net()
        e = torch.eye(8, dtype=m.D)[0]
        scales = {k: 1 for k in (*m.WRITES, "unwritten")}
        model = m.Model(e, e, scales, {k: e for k in scales})
        before = sample.probe.clone()
        ps = [
            m.commit(net, sample.visible, sample, model, flag)
            for flag in (False, True, False, True)
        ]
        self.assertTrue(torch.equal(sample.probe, before))
        self.assertAlmostEqual(float(ps[0].belief[0]), 3 / 4)
        self.assertAlmostEqual(float(ps[1].belief[0]), 1 / 4)
        self.assertTrue(m.same(ps[0].belief[1:], ps[1].belief[1:]))
        stats = m.revision(*ps, sample)
        self.assertEqual(stats["affected"], 2)
        self.assertEqual(stats["allBranchWrite"], 2)
        self.assertEqual(stats["unrelatedPreserved"], 2)
        self.assertTrue(m.equal(ps[0], ps[2]))
        self.assertTrue(m.equal(ps[1], ps[3]))
        torch.testing.assert_close(
            ps[0].scores["internal"], ps[0].scores["fold"], rtol=0, atol=1e-12
        )
        # The score interface is checked with the same dummy belief on both sides.
        probe = m.b.plan(sample.visible, e, ps[0].belief)
        score = m.score(sample, ps[0].belief, ps[0], probe)
        self.assertEqual(score["arms"]["passive"]["all"]["calls"], 0)
        self.assertEqual(score["arms"]["always"]["all"]["calls"], 4)
        for k in ps[0].scores:
            arm = score["arms"][k]["all"]
            self.assertEqual(arm["calls"], int(ps[0].request.sum()))
            self.assertEqual(arm["utility64"], 64 * arm["hits"] - arm["calls"])
        row = {
            "revision": stats,
            "selection": {"scales": scales, "validationCalls": 1},
            **score,
        }
        report = m.summary([row, row])
        self.assertFalse(report["strictGate"])
        self.assertEqual(report["arms"]["fold"]["all"]["hitsMinLeave"], 0)
        json.dumps(report, allow_nan=False)

    def test_unbought_outcome_cannot_change_decision(self):
        x = torch.tensor([[1, 2, 3], [4, 5, 6]], dtype=m.D)
        ask = torch.tensor([False, True])
        first = m.b.choose(x, ask, torch.tensor([0, 1]))
        changed = m.b.choose(x, ask, torch.tensor([1, 1]))
        self.assertEqual(first.tolist(), [1, 6])
        self.assertTrue(torch.equal(first, changed))


if __name__ == "__main__":
    unittest.main()
