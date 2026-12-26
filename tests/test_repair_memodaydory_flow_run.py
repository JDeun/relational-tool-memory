"""Exercise all worker routes and the new write audit with synthetic weights."""

import unittest
from unittest.mock import patch

import numpy as np

try:
    import torch
except ModuleNotFoundError:
    torch = None
else:
    import rtm_repair_memodaydory_flow_run as run
    from rtm_repair_memodaydory_flow_metrics import DIRECT
    from rtm_repair_memodaydory_flow_verify import verify
    from test_repair_memodaydory_flow_model import toy


@unittest.skipIf(torch is None, "requires torch")
class FlowRun(unittest.TestCase):
    def test_schedule(self):
        self.assertEqual(run.DIRECT, DIRECT)
        self.assertEqual(run.MODES[-2:], ("full", "hard"))
        order = run.schedule()
        self.assertEqual(order.shape, (3, 8, 19))
        self.assertTrue((np.sort(order) == np.arange(19)).all())
        self.assertTrue(np.array_equal(order, run.schedule()))

    def test_capture(self):
        with patch.object(run.bridge.core, "YN", (1, 2)), torch.no_grad():
            net, ids, loc, heads = toy(torch.float32)
            records = [("Is it more than 1 h?", "Time 61 min.", "Time 60 min.")] * 4
            rows = [run.route(net, ids, loc, j, heads, records, {}) for j in range(19)]
            raw = {}
            for key, shape in run.CAPTURES.items():
                for j, row in enumerate(rows):
                    if j < 11 and key not in run.slope.CAPTURES:
                        continue
                    expected = (*shape[:-1], 8) if shape[-1] == 3072 else shape
                    self.assertEqual(tuple(row[key].shape), expected)
                    self.assertEqual(row[key].numpy().dtype, run.capture_type(key))
                values = np.stack(
                    [
                        row.get(key, torch.zeros_like(rows[11][key])).numpy()
                        for row in rows
                    ]
                )
                raw[key] = np.repeat(values[:, None], 8, axis=1)
            relation, theta, vector, direct, mean = (t.numpy() for t in heads)
            audit = verify(
                raw, relation, theta, {"vector": vector, "direct": direct, "mean": mean}
            )
            self.assertEqual(audit["arms"]["11"]["writtenRows"], 64)
            self.assertEqual(audit["arms"]["18"]["writtenRows"], 0)
            self.assertEqual(audit["arms"]["17"]["pendingRows"], 64)
