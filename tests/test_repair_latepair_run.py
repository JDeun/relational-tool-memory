import unittest

import numpy as np
import rtm_repair_latepair_run as r
from rtm_repair_querybank_check import reconstruct
from test_repair_reliant_run import Net, tok


class Intervention(unittest.TestCase):
    def test_forward(self):
        route = np.repeat(list(np.ndindex(8, 2)), 8, axis=0)
        data = {
            "history": ["H"] * 64,
            "order": 4 * (route @ np.array([2, 1]))[:, None] + np.arange(4),
            "receipt": np.tile([1, 1, -1, -1], 16),
            "variant": np.arange(64) % 2,
            "route": route,
            "gram": np.tile(np.eye(4), (16, 4, 1, 1)),
            "cross": np.tile([1.0, 0.0, 0.0, 0.0], (128, 4, 1)),
            "query": ["Q"] * 128,
            "description": np.full((8, 2), "op"),
            "intro": "ab",
            "context": "ab",
            "request": "ab",
            "tail": "ab",
        }
        data["beta"] = np.linspace(-0.8, 0.2, 20)
        net = Net()
        raw = r.capture(net, tok, [1, 2], data, "cpu")
        self.assertEqual(raw["logits"].shape, (44, 128, 2, 2))
        self.assertFalse(
            any(x._forward_pre_hooks for x in net.model.language_model.layers)
        )
        for key in ("logits", "dot", "strength", "part", "lateDot"):
            np.testing.assert_array_equal(raw[key][19], raw[key][7])
            np.testing.assert_array_equal(
                raw[key][18],
                np.where(
                    (route[:, 0] == 2).reshape((128,) + (1,) * (raw[key].ndim - 2)),
                    raw[key][8],
                    raw[key][7],
                ),
            )
        a, b, c = reconstruct(
            raw["hidden"],
            data["order"],
            data["variant"],
            raw["labels"][7:11],
            raw["strength"][7:11],
        )
        for key, value in zip(
            ("part", "agree", "episode"), (a, b[..., None], c[..., None]), strict=True
        ):
            np.testing.assert_allclose(raw[key][7:11], value, atol=1e-9)
        self.assertFalse(raw["delta"][20:].any())
        self.assertFalse(raw["caseDelta"][20:].any())
        for j, k in ((41, 6), (43, 28)):
            np.testing.assert_array_equal(raw["logits"][j], raw["logits"][k])
        np.testing.assert_allclose(
            raw["late"][28:32] + raw["late"][32:36], 2 * raw["late"][24:28], atol=1e-10
        )
        np.testing.assert_array_equal(raw["late"][36:40], raw["agree"][36:40])
        np.testing.assert_allclose(
            raw["drop"][24:28, :, None] * [1, -1], raw["late"][24:28, :, :, 0], atol=0
        )

    def test_case_sign(self):
        import torch

        u, a, d = torch.tensor(
            [[0.6, 0.1], [0.5, -0.6], [0.4, -0.2]], dtype=torch.float64
        )
        for stage, want in [
            (20, [0.4, 0.64]),
            (24, [0.4, -0.2]),
            (28, [0.7, -0.68]),
            (32, [0.1, 0.28]),
            (40, [0.8, -0.44]),
            (42, [0.7, -0.68]),
        ]:
            _, actual = r.late(stage, u, a, a * (1 - u.abs()), d)
            np.testing.assert_allclose(actual, want)
        with self.assertRaises(ValueError):
            r.late(44, u, a, a, d)
