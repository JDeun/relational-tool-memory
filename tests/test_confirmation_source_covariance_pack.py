import unittest
from pathlib import Path

import numpy as np
import rtm_carry_online_budget_confirmation_source_covariance_live as live
import rtm_carry_online_budget_confirmation_source_covariance_pack as pack
import torch


class TestStatePreparation(unittest.TestCase):
    def test_training_only(self):
        with self.assertRaises(ValueError):
            live.read(Path(__file__))

    def test_time_order_and_rotation(self):
        g = np.random.default_rng(5758)
        n = 60
        v = {
            "ids": np.arange(n),
            "x": g.normal(size=(n, 2, 8)),
            "start": np.arange(n) * 3,
            "duration": g.integers(1, 12, size=n),
            "y": g.integers(0, 3, size=n),
            "pr": np.arange(n) % 2 == 0,
        }
        prior = np.array([0.2, 0.3, 0.5])
        a = pack.build(v, prior)
        self.assertEqual(set(a), set(live.TENSORS))
        np.testing.assert_array_equal(a["relation"], a["restored"])
        self.assertGreater(np.abs(a["rotated"] - a["relation"]).max(), 0.01)
        for i in (10, 23, 55):
            change = v["start"] + v["duration"] >= v["start"][i]
            b = pack.build(
                {**v, "y": np.where(change, (v["y"] + 1) % 3, v["y"])}, prior
            )
            for k in a:
                np.testing.assert_array_equal(a[k][i], b[k][i])

    def test_mock_reader(self):
        class Reader:
            def features(self, z, kind):
                p = z.unbind(-1)
                return torch.cat([p[0] * p[1], p[0] * p[1]], dim=-1)

        torch.set_num_threads(1)
        x = torch.randn(37, 3, 16, dtype=torch.float64)
        q = torch.randn(37, 16, dtype=torch.float64)
        b = torch.full((37, 3), 1 / 3, dtype=torch.float64)
        arrays = live.predict(
            Reader(),
            (x, q, b, x.roll(1, 0), x.clone()),
            [live.layer.initialize(j) for j in range(5)],
        )
        self.assertEqual(arrays["logits"].shape, (37, 8, 3))
        np.testing.assert_allclose(arrays["logits"][:, 5], np.log(b.numpy()))
        np.testing.assert_array_equal(arrays["logits"][:, 0], arrays["logits"][:, -1])
