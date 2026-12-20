import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np
import rtm_carry_online_budget_confirmation_source_ci_live as live
import torch


class MockReader:
    name = "synthetic"

    def features(self, z, kind):
        factor = {"hidden": 1, "preMLP": 2, "coefficients": 3}[kind]
        return factor * (z[..., 0] * z[..., 1]).repeat(1, 2)


class TestCILive(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(TemporaryDirectory()))
        self.data = self.root / "synthetic.npz"
        self.x = np.linspace(-1, 1, 11 * 16).reshape(11, 2, 8)
        self.y = np.arange(11) % 3
        self.seal()

    def seal(self, **changes):
        data = {"run": 5728, "registration": live.REG, "x": self.x, "y": self.y}
        np.savez(self.data, **{**data, **changes})
        self.enterContext(patch.object(live, "LOCK", live.prior.sha(self.data)))

    def test_seal_shapes_and_support(self):
        x, y = live.read(self.data)
        self.assertEqual(x.dtype, torch.float64)
        self.assertEqual(y.dtype, torch.long)
        with patch.object(live, "LOCK", "bad"), self.assertRaises(ValueError):
            live.read(self.data)
        for row in (
            {"run": 5727},
            {"registration": "other"},
            {"x": self.x.astype(np.float32)},
            {"x": self.x[:, :, :-1]},
            {"x": self.x * 1.01},
            {"x": np.full_like(self.x, np.nan)},
            {"y": self.y.astype(float)},
            {"y": self.y + 1},
            {"y": self.y[:-1]},
        ):
            self.seal(**row)
            with self.assertRaises(ValueError):
                live.read(self.data)

    def test_writes_controls_and_swap(self):
        x, _ = live.read(self.data)
        params = [live.initialize(i) for i in range(5)]
        self.assertEqual(sum(t.numel() for t in params[0]), 243)
        scores, z, h = live.predict(MockReader(), x, params)
        self.assertEqual(scores.shape, (9, 11, 3))
        self.assertEqual(z.shape, (9, 11, 8, 2))
        self.assertEqual(h.shape, (9, 11, 16))
        for value in (scores, z, h):
            self.assertTrue(torch.equal(value[0], value[-1]))
        wrong = self.x.copy()
        wrong[:, 0, :4] = wrong[:, 0, [3, 1, 2, 0]]
        np.testing.assert_array_equal(x, self.x)
        for arm, features in ((0, self.x), (7, wrong)):
            augmented = np.concatenate((features, np.ones((11, 2, 1))), axis=-1)
            encoder, weight, bias = [v.detach().numpy() for v in params[0]]
            expected = 0.15 * np.tanh(np.einsum("nai,aij->nja", augmented, encoder))
            np.testing.assert_allclose(z[arm], expected, atol=1e-14, rtol=0)
            design = np.column_stack((expected.reshape(11, 16) / 0.1, h[arm]))
            np.testing.assert_allclose(
                scores[arm], design @ weight + bias, atol=1e-14, rtol=0
            )
        self.assertTrue(torch.equal(z[5], z[0]))
        self.assertTrue(torch.equal(z[6, ..., 0], z[0, ..., 0]))
        self.assertEqual(float(z[6, ..., 1].abs().max()), 0.0)
        self.assertEqual(float(h[4:7].abs().max()), 0.0)
        self.assertFalse(torch.equal(scores[7], scores[0]))

    def test_minibatch_optimization_and_cross_entropy(self):
        x, y = live.read(self.data)
        seed = live.SEEDS[0]
        batch = live.batch_indices(len(x), seed)[:2]
        original = live.initialize(seed)
        z = live.write(x[batch[0]], original)
        h = live.prior.features(MockReader(), z, "hidden")
        pred = live.prior.logit(z, h, original)
        loss = -pred.log_softmax(1)[torch.arange(64), y[batch[0]]].mean()
        fitted, stats = live.train(MockReader(), "hidden", x, y, seed, batch)
        self.assertAlmostEqual(stats[0, 0], loss.item(), places=13)
        self.assertEqual(stats.shape, (2, 2))
        self.assertGreater(stats[0, 1], 0)
        self.assertFalse(torch.equal(fitted[0], original[0]))
        self.assertTrue(all(not t.requires_grad for t in fitted))

    def test_shared_batches_archive_and_mock_live_audit(self):
        def fit(reader, method, x, y, seed, batch):
            i = live.SEEDS.index(seed)
            expected = np.random.default_rng(572900 + i).integers(len(x), size=(96, 64))
            np.testing.assert_array_equal(batch, expected)
            return [a.detach() for a in live.initialize(seed)], np.zeros((96, 2))

        with (
            patch.object(live.prior, "Live") as factory,
            patch.object(live, "train", side_effect=fit) as train,
            patch("builtins.print"),
        ):
            reader = factory.return_value
            reader.features.side_effect = MockReader().features
            reader.finish.return_value = {"revision": "synthetic"}
            for name in ("qwen", "gemma", "qwen"):
                live.run(name, None, self.data, self.root)
            self.assertEqual(train.call_count, 45)
            self.assertEqual(reader.finish.call_count, 3)
            self.assertEqual(reader.finish.call_args.args[0].shape, (8, 8, 2))
        for run, name in ((5729, "qwen"), (5730, "gemma")):
            stem = (
                self.root
                / f"rtm-autoresearch-{run}-confirmation-source-ci_live-{name}.json"
            )
            doc = json.loads(stem.read_text())
            self.assertEqual(doc["raw"], live.prior.sha(stem.with_suffix(".npz")))
            self.assertEqual(doc["seeds"], [570300, 570301, 570302])
            with np.load(stem.with_suffix(".npz")) as f:
                self.assertEqual(f["logits"].shape, (3, 9, 8, 3))
                self.assertEqual(f["encoder"].shape, (3, 5, 2, 9, 8))
                self.assertEqual(f["weight"].shape, (3, 5, 32, 3))
                self.assertEqual(f["bias"].shape, (3, 5, 3))
                self.assertEqual(f["batch"].shape, (3, 96, 64))
                self.assertEqual(f["loss"].shape, (3, 5, 96, 2))
