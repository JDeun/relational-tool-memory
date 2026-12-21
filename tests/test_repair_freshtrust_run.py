import unittest
from unittest.mock import patch

import numpy as np
import rtm_repair_freshtrust_run as flow
import rtm_repair_reliant_run as r
from test_repair_reliant_run import Net, tok


class Extended(unittest.TestCase):
    def test_full_synthetic_capture(self):
        net = Net()
        route = np.repeat(list(np.ndindex(8, 2)), 8, axis=0)
        gram = np.tile(np.eye(4), (16, 4, 1, 1))
        data = {
            "history": ["H"] * 64,
            "order": 4 * (route @ np.array([2, 1]))[:, None] + np.arange(4),
            "receipt": np.tile([1, 1, -1, -1], 16),
            "variant": np.arange(64) % 2,
            "route": route,
            "gram": gram,
            "cross": np.tile([1.0, 0.0, 0.0, 0.0], (128, 4, 1)),
            "query": ["Q"] * 128,
            "description": np.full((8, 2), "op"),
            "intro": "ab",
            "context": "ab",
            "request": "ab",
            "tail": "ab",
        }
        data["beta"] = np.ones(20) * 0.1
        raw = r.capture(net, tok, [1, 2], data, "cpu", extended=True)
        self.assertEqual(raw["logits"].shape, (19, 128, 2, 2))
        np.testing.assert_array_equal(raw["logits"][5], raw["logits"][12])
        np.testing.assert_array_equal(raw["strength"][16:18], 1)
        np.testing.assert_array_equal(raw["logits"][18], raw["logits"][5])
        self.assertFalse(raw["delta"][17].any())
        np.testing.assert_allclose(raw["strength"][6], -raw["strength"][5])
        self.assertTrue((raw["lateDelta"][3] > 0).all())
        self.assertFalse(raw["delta"][3].any())
        self.assertFalse(raw["lateDot"][:3].any())
        self.assertFalse(
            any(layer._forward_pre_hooks for layer in net.model.language_model.layers)
        )

        for key in ("read", "strength", "labels"):
            np.testing.assert_allclose(raw[key][13:15], -raw[key][9:11])
        np.testing.assert_array_equal(raw["logits"][5], raw["logits"][15])
        with self.assertRaises(ValueError):
            r.assignments(16, data)

    @patch.object(flow, "run")
    def test_parameters(self, mock):
        flow.collect("qwen", "path", "source", "sink")
        mock.assert_called_once_with(
            "qwen",
            "path",
            "source",
            "sink",
            "cuda",
            source=flow.src,
            base=7132,
            extended=True,
        )
