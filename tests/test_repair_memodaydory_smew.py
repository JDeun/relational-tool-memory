import json
import unittest
from unittest.mock import patch

import rtm_repair_memodaydory_smew as s
import torch


def tiny():
    eye = torch.eye(8, dtype=s.D)
    weights = {
        "model.layers.1.norm.weight": eye.sum(0),
        "model.layers.1.mixer.up_proj.weight": eye[:3],
        s.DOWN + ".weight": eye[:3].T / 4,
        s.DOWN + ".bias": eye[0] / 5,
        "model.layers.2.norm.weight": eye.sum(0),
        "model.layers.2.mixer.up_proj.weight": eye[1:4],
        "model.layers.2.mixer.down_proj.weight": eye[1:4].T / 8,
    }
    cfg = {
        "model_type": "dory2",
        "hidden_act": "relu2",
        "n_input_layers": 3,
        "n_recurrent_layers": 0,
        "n_output_layers": 0,
        "loop_input_mixing": True,
        "layer_types": ["mlp"] * 3,
        "rms_norm_eps": 1e-4,
    }
    return s.Dory(cfg, weights)


def hand_data():
    command = torch.tensor([[1, -1], [-1, 1], [1, 1], [-1, -1]], dtype=s.D)
    result = torch.tensor([[-1, 1], [1, 1], [1, -1], [-1, -1]], dtype=s.D)
    labels = result.gather(1, (command > 0).long())
    x = torch.zeros(4, 3, 8, dtype=s.D)
    x[:, :2, 0] = command
    x[:, 2, 1:3] = result
    x[:, 2, 1] *= 2
    return s.g.Sample(x, x.roll(2, 2), command, result, labels)


class SmewTest(unittest.TestCase):
    def test_class_means_and_input_projection(self):
        x = torch.tensor([[1, 1], [3, 1], [-2, 0]], dtype=s.D)
        y = torch.tensor([1, 1, -1])
        self.assertEqual(s.difference(x, y).tolist(), [2, 0.5])
        with self.assertRaises(ValueError):
            s.difference(x, torch.ones_like(y))
        data = hand_data()
        cmd, ab = s.estimate(data.signals, data)
        self.assertEqual(cmd.tolist(), [1, 0, 0, 0, 0, 0, 0, 0])
        self.assertEqual(ab[1:3].tolist(), [[2, 0], [0, 1]])

    def test_exact_two_coordinate_write(self):
        original = torch.arange(24, dtype=s.D).reshape(3, 8)
        before = original.clone()
        command = torch.tensor([-1, 1, 0.5], dtype=s.D)
        values = torch.tensor([[-1, 1], [-1, 1], [0, 1]], dtype=s.D)
        state = s.inject(original, command, values)
        self.assertEqual(state[:, :2].tolist(), [[0, -1], [0, 1], [0.5, 0.25]])
        self.assertTrue(s.g.same(state[:, 2:], original[:, 2:]))
        self.assertTrue(s.g.same(before, original))
        self.assertTrue(torch.equal(state[:, :2].sum(1), s.combine(command, values)))

    def test_skip_only_safe_rows(self):
        eps = torch.finfo(s.D).eps
        ab = torch.tensor(
            [
                [0.1, 0.2],
                [-0.9, -0.6],
                [-0.7, 0.6],
                [0.1, 0.9],
                [0.0, 0.1],
                [0.5 + eps, 0.8],
                [0.5, 0.5],
                [0.1, 0.1],
            ],
            dtype=s.D,
        )
        x = torch.arange(8, dtype=s.D)[:, None] / 4
        cmd = torch.tensor([-1], dtype=s.D)
        with patch.object(s, "source", wraps=s.source) as call:
            out = s.shortcut(x, ab, cmd, 0.5)
            self.assertEqual(call.call_count, 1)
            self.assertTrue(torch.equal(call.call_args.args[0], x[2:]))
        self.assertEqual(out.skipped.tolist(), [True, True] + [False] * 6)
        compare = s.classify(s.combine(s.source(x, cmd), ab), 0.5)
        self.assertTrue(torch.equal(compare[0], out.positive))
        self.assertTrue(torch.equal(compare[1], out.high))
        self.assertFalse(s.shortcut(x, ab, cmd, 0.0).skipped.any())
        with patch.object(s, "source", side_effect=AssertionError("unnecessary dot")):
            self.assertTrue(s.shortcut(x[:2], ab[:2], cmd, 0.5).skipped.all())

    def test_replay_and_cost(self):
        net = tiny()
        data = hand_data()
        axes = torch.eye(8, dtype=s.D)[:3]
        head = s.estimate(data.signals, data)
        # Hand-defined coefficients, no fit, generator or registered rows.
        read = axes[0] - axes[1]
        heads = {
            "input": head,
            "l0": s.estimate(data.h, data),
            "mlp": read,
            "collapsed": net.w[s.DOWN + ".weight"].T @ read,
            "both": torch.zeros(80, dtype=s.D),
            "ridge": head,
        }
        with patch.object(s, "predict", wraps=s.predict) as calls:
            audit = s.assess(net, data, heads, 0.4, axes)
        self.assertEqual([v.args[2] for v in calls.call_args_list], [0, 1, 0, 1])
        self.assertTrue(audit["replayed"])
        self.assertEqual(audit["checks"]["direct"]["differentBits"], 0)
        self.assertLess(audit["checks"]["fold"]["maxError"], 1e-12)
        self.assertEqual(audit["selection"]["editSequenceSkipped"], [2] * 4)
        results = s.summary([audit, audit])
        self.assertEqual(results["selection"]["dotsPerRequest"], 2.5)
        self.assertEqual(results["arms"]["direct"]["hitsMinLeave"], 0)
        self.assertEqual(results["mlpArms"]["fold"]["pairsMinLeave"], 0)
        json.dumps(results, allow_nan=False)

    def test_paired_fixes(self):
        target = torch.tensor([[True, True], [True, False], [False, False]])
        ref = torch.tensor([[True, True], [False, True], [False, False]])
        test = torch.tensor([[False, True], [True, False], [False, True]])
        stats = s.contrast(test, target, ref)
        self.assertEqual(stats["pairFixOverArm"], 2)
        self.assertEqual(stats["pairLossOverArm"], 1)
        self.assertEqual(stats["fixOverArm"], 2)
        self.assertEqual(stats["lossOverArm"], 2)


if __name__ == "__main__":
    unittest.main()
