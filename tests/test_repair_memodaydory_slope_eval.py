"""End-to-end synthetic checks without accessing either registered panel."""

import json
import unittest
from unittest.mock import patch

import numpy as np

try:
    import torch
except ModuleNotFoundError:
    torch = None
else:
    import rtm_repair_memodaydory_core as core
    import rtm_repair_memodaydory_slope_eval as run
    import rtm_repair_memodaydory_slope_score as score
    from test_repair_memodaydory_slope_write import make


@unittest.skipIf(torch is None, "requires torch")
class TestEval(unittest.TestCase):
    def test_schedule(self):
        order = run.schedule()
        self.assertEqual(order.shape, (3, 8, 11))
        self.assertEqual(order.dtype, np.int64)
        np.testing.assert_array_equal(order, run.schedule())
        self.assertTrue(np.all(np.sort(order) == np.arange(11)))
        self.assertEqual(run.DIRECT, score.metrics.DIRECT)
        self.assertEqual(len(set(run.ARMS)), 11)
        self.assertEqual(run.ARMS[2], "learned")

    def test_routes(self):
        self.enterContext(patch.object(core, "YN", (1, 2)))
        net, args = make(torch.float32)
        ids, loc, *heads = args
        records = [("is it blue?", "blue 220 ms", "white 300 ms")] * 4
        outputs = [run.route(net, ids, loc, j, heads, records, {}) for j in range(11)]
        for result in outputs:
            self.assertEqual(set(result), set(run.CAPTURES))
        raw = {
            k: np.stack([np.repeat(row[k].numpy()[None], 8, axis=0) for row in outputs])
            for k in run.CAPTURES
        }
        raw["probe"] = np.tile(net._probe(outputs[0]["h42"]).numpy(), (8, 1))
        for k in ("numeric", "near", "boundary", "shared"):
            raw[k] = np.zeros((8, 4), bool)
        raw["signal"] = np.ones((8, 4), bool)
        relation, theta, v, w, mean = (t.numpy() for t in heads)
        trace = score.check.verify(
            raw, relation, theta, {"vector": v, "direct": w, "mean": mean}
        )
        self.assertEqual(trace["writtenRows"], 64)
        controls = score.controls.verify(raw, relation, theta, records * 8)
        self.assertTrue(controls["removedExact"])
        self.assertEqual(controls["strong"], 64)
        self.assertEqual(controls["pending"], 0)
        with self.assertRaises(ValueError):
            run.route(net, ids, loc, 11, heads, records, {})

    def test_effects(self):
        shape = (11, 8, 8)
        scores = np.zeros(shape, np.float32)
        scores[2] = 1.0
        scores[7] = -1.0
        scores[4] = 0.5
        raw = {
            "bits": scores > 0,
            "amplitude": np.ones(shape, np.float32),
            "final": scores,
            "strong": np.zeros(shape, bool),
            "sent": np.zeros(shape, bool),
        }
        raw["strong"][9] = True
        raw["bits"][9] = True
        layout = np.arange(32).reshape(8, 4)
        yes = np.zeros((8, 4, 2), bool)
        yes[:, :2, 0] = True
        yes[::2, 2:] = True
        result = score.diagnostics(raw, yes, layout)
        json.dumps(result, allow_nan=False)
        self.assertEqual(result["active"], 64)
        self.assertNotIn("9", result["meanLogLoss"])
        self.assertEqual(result["maxEvenShift"], 0)
        self.assertEqual(result["maxOddShift"], 1)
        self.assertEqual(result["directResidual"]["4"]["mae"], 0.5)
        raw["amplitude"][2, 1, 1] = 0
        with self.assertRaises(ValueError):
            score.diagnostics(raw, yes, layout)
