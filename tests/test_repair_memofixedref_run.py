import unittest

import numpy as np
import rtm_repair_memofixedref_run as r
import torch
from test_repair_memocenter_layer import Curve, example


class Anchor(unittest.TestCase):
    def test_arms(self):
        d = r.src.report()[1]
        t = Curve()
        rec, _, _ = example(1024)
        U = torch.rand(6, 8)
        x = torch.randn(1024, 2, 3)
        b = x.repeat(4, 1, 1, 1)
        y = (0.5 * torch.tanh(16 * x)) @ U[3:]
        sign = torch.tensor(1 - 2 * d["rows"][:, 4, None], dtype=torch.float32)
        full = r.paired(t, rec, y[:, 0], y[:, 1] * sign).numpy()
        data = dict(
            **{k: z.numpy() for k, z in rec.items()},
            off=t.project(rec["replayed"]).numpy(),
            frozen_internal_direction=U.numpy(),
            signals=torch.cat([b, b], -1).numpy(),
            contextSignal=b[:, None].numpy(),
            logits=np.stack([full] * 4),
            contextLogits=np.stack([full] * 4)[:, None],
        )
        z = r.capture(t, d, "cpu", data)
        self.assertEqual(z["anchored"].shape, (4, 2, 2, 4, 1024, 2))
        np.testing.assert_array_equal(z["replayError"], 0)
        self.assertFalse(np.array_equal(z["anchored"][:, 0], z["neutral"]))
        data["logits"][1, 0, 0, 0] += 1
        with self.assertRaises(ValueError):
            r.capture(t, d, "cpu", data)

    def test_constant(self):
        d = r.src.report()[1]
        d["anchor"][0] = 0.3
        with self.assertRaises(AssertionError):
            r.capture(None, d, "cpu", {})
