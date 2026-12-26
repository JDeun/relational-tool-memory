"""GANTLINE hand checks with tiny fields and fictional counters only."""

import unittest
from unittest.mock import patch

try:
    import torch
except ModuleNotFoundError:
    torch = None
else:
    import rtm_repair_memodaydory_gantline as g


def _toy():
    cfg = {
        "model_type": "dory2",
        "hidden_act": "relu2",
        "loop_input_mixing": True,
        "layer_types": ["linear_attention", "mlp", "linear_attention"],
        "n_input_layers": 3,
        "n_recurrent_layers": 0,
        "n_output_layers": 0,
        "rms_norm_eps": 1e-5,
        "linear_num_householder": 1,
        "linear_num_key_heads": 1,
        "linear_num_value_heads": 2,
        "linear_value_head_dim": 1,
        "linear_key_head_dim": 2,
    }
    w = {
        "model.layers.1.norm.weight": torch.ones(2),
        "model.layers.1.mixer.up_proj.weight": torch.eye(2),
        "model.layers.1.mixer.down_proj.weight": torch.eye(2) / 4,
        "model.layers.2.norm.weight": torch.ones(2),
    }
    p = "model.layers.2.mixer."
    for j, tag in enumerate(("v", "k", "q", "a", "b", "z", "out")):
        w[p + tag + "_proj.weight"] = (
            torch.tensor([[1.0, -0.25], [0.5, 0.25]]) * (j + 1) / 8
        )
    w[p + "conv1d.weight"] = (torch.arange(24).reshape(6, 1, 4).float() - 11) / 16
    w[p + "A_log"] = torch.zeros(2)
    w[p + "dt_bias"] = torch.tensor([0.5, -0.5])
    w[p + "norm.weight"] = torch.tensor([1.2, 0.75])
    return cfg, w


def _record(value):
    row = dict.fromkeys(
        ["ms", "peak", "extra", "p95Ms", "medianMs", "usPerRead"], value
    )
    return {"accurate": True, "rows": [row.copy() for _ in range(3)]}


@unittest.skipIf(torch is None, "torch")
class Gantline(unittest.TestCase):
    def test_only_accumulator_reused(self):
        cfg, w = _toy()
        path = "model.layers.2.mixer."
        x = torch.tensor([[[0.5, 0.25], [-1.0, 0.125], [1.0, 0.0]]])
        original = x.clone()
        before = {k: v.clone() for k, v in w.items()}
        expected = g.network(cfg, w, "separate")._channels(x, path, (2, 2, 2))
        original_sum = g.fm.accumulate
        accumulators = []

        def record(*args):
            z = original_sum(*args)
            accumulators.append(z)
            return z

        with patch.object(g.fm, "accumulate", side_effect=record):
            actual = g.network(cfg, w, "inplace")._channels(x, path, (2, 2, 2))
        self.assertEqual(len(accumulators), 3)
        for out, stored in zip(actual, accumulators, strict=True):
            self.assertEqual(out.data_ptr(), stored.data_ptr())
        torch.testing.assert_close(actual, expected, rtol=1e-6, atol=1e-7)
        torch.testing.assert_close(x, original, rtol=0, atol=0)
        torch.testing.assert_close(w, before, rtol=0, atol=0)

    def test_oracle(self):
        cfg, w = _toy()
        oracle = g.Dory(cfg, {k: v.double() for k, v in w.items()}, g.recurrent)
        x = torch.arange(20).reshape(2, 5, 2).float() / 16 - 0.5
        params = [
            torch.arange(16).reshape(2, 2, 4).float() / 10,
            torch.ones(2, 3),
            torch.tensor([1.0, -1.0, 2.0, 0.25]),
        ]
        ref = g.bt.score(oracle, "full", x, params, True)
        for mode in g.MODES:
            result = torch.empty(2)
            marks = []
            net = g.network(cfg, w, mode)
            g.rail._path(net, mode, x, params, result, marks.append)
            self.assertEqual(marks, list(range(5)))
            torch.testing.assert_close(result.double(), ref, rtol=0, atol=1e-5)
            self.assertTrue(torch.equal(result > 0, ref > 0))
            self.assertFalse(hasattr(net, "pool"))

    def test_all_four_strict_and_accurate(self):
        base = _record(5)
        winner = _record(4)
        self.assertTrue(g.compare(base, winner)["pass"])
        for k in ("ms", "peak", "extra", "p95Ms"):
            tie = _record(4)
            tie["rows"][1][k] = 5
            result = g.compare(base, tie)
            self.assertEqual(result["wins"][k], 2)
            self.assertEqual(result["delta"][1][k], 0)
            self.assertFalse(result["pass"])
        winner["accurate"] = False
        self.assertFalse(g.compare(base, winner)["pass"])

    def test_p95_is_second_largest_of_24(self):
        trace = {
            "warmNs": [10, 10],
            "batchNs": list(range(10, 34)),
            "totalNs": 600,
            "startPeak": 10,
            "peak": 10,
            "stagePeaks": [[10] * 5] * 26,
            "stageNs": [[1] * 5] * 26,
        }
        self.assertEqual(g.rail.stats(trace)["p95Ms"], 32 / 1e6)

    def test_schedule(self):
        self.assertEqual(g.MODES, ("adaptive", "separate", "inplace"))
        self.assertEqual(g.CASES, ("1492101", "1492102"))
        runs = list(g.order())
        self.assertEqual(len(set(runs)), 18)
        for case in g.CASES:
            modes = [m for seed, _, m in runs if seed == case]
            self.assertEqual(modes[::3], list(g.MODES))
            for start in (0, 3, 6):
                self.assertEqual(set(modes[start : start + 3]), set(g.MODES))
        with self.assertRaises(ValueError):
            g.network(*_toy(), "tiled")
        with self.assertRaises(ValueError):
            g.check({"runs": []})
