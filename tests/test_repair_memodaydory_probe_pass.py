"""Independent tiny end-to-end replay and prediction closure."""

import unittest
from unittest.mock import patch

import numpy as np

try:
    import torch
except ModuleNotFoundError:
    torch = None
else:
    import rtm_repair_memodaydory_core as core
    import rtm_repair_memodaydory_probe_pass as run
    from rtm_repair_memodaydory_head_toy import fixture


@unittest.skipIf(torch is None, "requires torch")
class ProbePass(unittest.TestCase):
    def test_complete_prediction(self):
        self.enterContext(patch.object(core, "YN", (1, 2)))
        c, w, ids, loc, heads = fixture(torch.float32, 987991)
        d = w["model.embed_tokens.weight"].shape[-1]
        rng = np.random.default_rng(987992)
        params = {
            k: rng.standard_normal((4, 2 * d if k == "relation" else d))
            for k in run.HEADS
        }
        params["scales"] = np.ones((4, 2))
        history = np.array([[[1, 1], [1, -1]]] * 4, dtype=np.int8)
        net = run.Audit(c, w, chunk=2)
        data = run.run(net, ids, loc, history, params, heads)
        for a, b in (
            ("h31", "erase"),
            ("margin", "zeroMargin"),
            ("positive", "reapply"),
        ):
            self.assertEqual(data[a].tobytes(), data[b].tobytes())
        self.assertTrue(data["delta"].any())
        self.assertEqual(data["bits"].shape, (24, 8))
        bits = dict(zip(run.ARMS, data["bits"], strict=True))
        for a, b in (("31individual", "erase"), ("write", "reapply")):
            np.testing.assert_array_equal(bits[a], bits[b])
        self.assertTrue(bits["yes"].all())
        self.assertFalse(bits["no"].any())
        self.assertEqual(bits["recent"].tolist(), [True, False] * 4)
        np.testing.assert_array_equal(bits["full"], data["margin"] > 0)
