import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np
import rtm_carry_online_budget_confirmation_source_order_temporal_live as temporal
import torch


class MockReader:
    def features(self, z, kind):
        factor = {"hidden": 1, "preMLP": 2, "coefficients": 3}[kind]
        return factor * (z[..., 0] * z[..., 1]).repeat(1, 2)


class TemporalLive(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(TemporaryDirectory()))
        self.data = self.root / "synthetic.npz"
        self.fixture = {
            "run": 5720,
            "registration": temporal.REG,
            "catalog": np.arange(64)[:, None] >> np.arange(5, -1, -1) & 1,
            "counts": np.full(64, 64),
            "hits": np.arange(64),
        }
        self.fixture["catalog"] = self.fixture["catalog"].reshape(64, 2, 3)
        self._seal()

    def _seal(self, **kwargs):
        np.savez(self.data, **{**self.fixture, **kwargs})
        self.enterContext(patch.object(temporal, "LOCK", temporal.prior.sha(self.data)))

    def test_reject_invalid_training_data(self):
        with patch.object(temporal, "LOCK", "unsealed"), self.assertRaises(ValueError):
            temporal.read(self.data)
        for change in (
            {"run": 1},
            {"registration": "wrong"},
            {"catalog": self.fixture["catalog"][::-1]},
            {"counts": np.full(64, 64.0)},
            {"counts": np.full(64, 63)},
            {"counts": np.array([0, 128] + [64] * 62)},
            {"hits": np.full(64, -1)},
            {"hits": np.full(64, 65)},
            {"hits": np.zeros((64, 1), dtype=int)},
        ):
            self._seal(**change)
            with self.assertRaises(ValueError):
                temporal.read(self.data)

    def test_swap_and_recovery_with_all_controls(self):
        c, n, hits = temporal.read(self.data)
        self.assertEqual((n.sum(), hits.sum()), (4096, 2016))
        models = [temporal.prior.initialize(i) for i in range(5)]
        x, z, h = temporal.predict(MockReader(), c, models)
        expected = np.array(
            [i // 8 * 8 + (0, 1, 4, 5, 2, 3, 6, 7)[i % 8] for i in range(64)]
        )
        np.testing.assert_array_equal(temporal.DONOR, expected)
        self.assertEqual(x.shape, (9, 64))
        self.assertEqual(z.shape, (9, 64, 8, 2))
        self.assertEqual(h.shape, (9, 64, 16))
        for value in (x, z, h):
            self.assertTrue(torch.equal(value[-2], value[0, expected]))
            self.assertTrue(torch.equal(value[-1], value[0]))
        self.assertTrue(torch.equal(z[0, ..., 1], z[-2, ..., 1]))
        self.assertFalse(torch.equal(z[0, ..., 0], z[-2, ..., 0]))
        self.assertTrue(torch.equal(z[0], z[5]))
        self.assertTrue(torch.equal(z[0, ..., 0], z[6, ..., 0]))
        self.assertEqual(float(z[6, ..., 1].abs().max()), 0.0)
        self.assertEqual(float(h[4:7].abs().max()), 0.0)
        self.assertTrue(
            torch.equal(h[3], temporal.prior.features(None, z[3], "direct"))
        )

    def test_mock_training_handoff_and_replay(self):
        def fit(reader, kind, c, n, hits, seed):
            self.assertEqual((n.sum(), hits.sum()), (4096, 2016))
            params = [t.detach() for t in temporal.prior.initialize(seed)]
            return params, np.zeros((96, 2))

        with (
            patch.object(temporal.prior, "Live") as factory,
            patch.object(temporal.prior, "train", side_effect=fit) as train,
            patch("builtins.print"),
        ):
            reader = factory.return_value
            reader.features.side_effect = MockReader().features
            reader.finish.return_value = {"revision": "synthetic"}
            temporal.run("qwen", None, self.data, self.root)
            self.assertEqual(
                [(c.args[1], c.args[5]) for c in train.call_args_list],
                [(kind, seed) for seed in temporal.SEEDS for kind in temporal.METHODS],
            )
            self.assertEqual(reader.finish.call_args.args[0].shape, (8, 8, 2))
            temporal.run("qwen", None, self.data, self.root)
            temporal.run("gemma", None, self.data, self.root)
        for run, name in ((5721, "qwen"), (5722, "gemma")):
            stem = (
                self.root
                / f"rtm-autoresearch-{run}-confirmation-source-order_temporal_live-{name}.json"
            )
            doc = json.loads(stem.read_text())
            self.assertEqual(doc["run"], run)
            self.assertEqual(doc["steps"], 96)
            self.assertEqual(doc["seeds"], [570300, 570301, 570302])
            self.assertEqual(doc["raw"], temporal.prior.sha(stem.with_suffix(".npz")))
            with np.load(stem.with_suffix(".npz")) as archive:
                self.assertEqual(archive["logits"].shape, (3, 9, 64))
                self.assertEqual(archive["loss"].shape, (3, 5, 96, 2))
                self.assertEqual(archive["encoder"].shape, (3, 5, 2, 4, 8))
                np.testing.assert_array_equal(archive["donor"], temporal.DONOR)
