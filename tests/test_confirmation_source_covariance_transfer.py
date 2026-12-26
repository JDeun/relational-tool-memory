import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np
import rtm_carry_online_budget_confirmation_source_covariance_transfer as transfer
import torch

live = transfer.live


class Reader:
    def __init__(self):
        self.audit = None

    def features(self, z, kind):
        a, b = z.unbind(-1)
        scale = {"hidden": 1, "preMLP": 2, "coefficients": 3}[kind]
        return scale * torch.cat((a * b, a * b.square()), -1)

    def finish(self, rows):
        self.audit = rows.clone()
        return {"revision": "mock"}


class CovarianceTransfer(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(TemporaryDirectory()))
        self.weights = self.root / "weights.npz"
        self.inputs = self.root / "inputs.npz"
        rng = np.random.default_rng(41)
        n = 33
        c = rng.normal(size=(n, 3, 16))
        c = (c - c.mean(axis=1, keepdims=True)) / 25
        self.data = {
            "run": 5762,
            "registration": "b" * 40,
            "sizes": [7, 26],
            "base": rng.dirichlet([2, 4, 5], size=n),
            "relation": c,
            "rotated": np.roll(c, 1, axis=1),
            "restored": c.copy(),
            "query": rng.normal(size=(n, 16)) / 4,
        }
        self.params = {
            "run": live.RUN["qwen"],
            "name": "qwen",
            "registration": live.REG,
            "arms": live.ARMS,
            "seeds": live.SEEDS,
            "steps": 48,
            "encoder": rng.normal(size=(3, 5, 2, 16, 8)) / 4,
            "weight": rng.normal(size=(3, 5, 16)) / 100,
        }
        np.savez(self.inputs, **self.data)
        np.savez(self.weights, **self.params)
        self.reader = Reader()
        self.factory = self.enterContext(
            patch.object(live, "Live", return_value=self.reader)
        )
        self.enterContext(patch.object(live.layer, "fit", side_effect=AssertionError))
        self.enterContext(patch("builtins.print"))

    def args(self, name):
        return [
            name,
            "no-real-model",
            str(self.weights),
            str(self.inputs),
            str(self.root),
            "--inputs-lock",
            live.sha(self.inputs),
            "--weights-lock",
            live.sha(self.weights),
        ]

    def test_cli_frozen_both_backbones_and_shapes(self):
        for name, run in (("qwen", 5763), ("gemma", 5764)):
            np.savez(
                self.weights, **{**self.params, "name": name, "run": live.RUN[name]}
            )
            transfer.main(self.args(name))
            dest = (
                self.root
                / f"rtm-autoresearch-{run}-confirmation-source-ci_holdout-{name}.json"
            )
            raw = dest.with_suffix(".npz")
            doc = json.loads(dest.read_text())
            self.assertEqual(doc["inputDigest"], live.sha(self.inputs))
            self.assertEqual(doc["weightsDigest"], live.sha(self.weights))
            self.assertEqual(doc["registration"], "b" * 40)
            self.assertEqual(doc["trainingRegistration"], live.REG)
            self.assertEqual(doc["raw"], live.sha(raw))
            self.assertEqual(doc["live"]["revision"], "mock")
            self.assertEqual(self.reader.audit.shape, (8, 8, 2))
            with np.load(raw, allow_pickle=False) as f:
                self.assertEqual(f["run"].item(), run)
                self.assertEqual(f["logits"].shape, (33, 3, 8, 3))
                self.assertEqual(f["writes"].shape, (33, 3, 8, 3, 8, 2))
                self.assertEqual(f["features"].shape, (33, 3, 8, 3, 16))
                self.assertNotIn("trainY", f)
                for key in ("logits", "writes", "features"):
                    np.testing.assert_array_equal(f[key][:, :, 0], f[key][:, :, -1])
                for seed in range(3):
                    coeff = self.params["weight"][seed, 3]
                    expected = (
                        np.log(self.data["base"]) + f["features"][:, seed, 3] @ coeff
                    )
                    np.testing.assert_allclose(
                        f["logits"][:, seed, 3], expected, rtol=0, atol=1e-14
                    )
                    np.testing.assert_allclose(
                        f["logits"][:, seed, 5],
                        np.log(self.data["base"]),
                        rtol=0,
                        atol=1e-14,
                    )
                self.assertFalse(
                    np.array_equal(f["writes"][:, :, 0], f["writes"][:, :, 6])
                )
            with self.assertRaises(FileExistsError):
                transfer.main(self.args(name))
        self.assertEqual(self.factory.call_count, 2)

    def test_blind_input_contract(self):
        for change in (
            {"trainY": [1]},
            {"y": [2]},
            {"sizes": [0, 33]},
            {"sizes": [1, 30]},
            {"sizes": [7.0, 26.0]},
            {"run": 5758},
            {"registration": ["a" * 40]},
            {"registration": "short"},
            {"base": self.data["base"] * 0.5},
            {"query": self.data["query"].astype(np.float32)},
            {"relation": self.data["relation"][:-1]},
            {"rotated": np.full((33, 3, 16), np.nan)},
        ):
            np.savez(self.inputs, **{**self.data, **change})
            with self.assertRaises(ValueError):
                transfer.main(self.args("qwen"))
        np.savez(self.inputs, **{**self.data, "restored": self.data["rotated"]})
        with self.assertRaises(AssertionError):
            transfer.main(self.args("qwen"))
        self.factory.assert_not_called()

    def test_weight_metadata_and_locks_before_reader(self):
        for key in ("--weights-lock", "--inputs-lock"):
            args = self.args("qwen")
            args[args.index(key) + 1] = "0" * 64
            with self.assertRaises(ValueError):
                transfer.main(args)
        for change in (
            {"run": 5760},
            {"registration": "a" * 40},
            {"name": "gemma"},
            {"steps": 49},
            {"seeds": live.SEEDS[::-1]},
            {"arms": live.ARMS[::-1]},
            {"encoder": self.params["encoder"][0]},
            {"weight": np.zeros((3, 5, 16), dtype=np.float32)},
        ):
            np.savez(self.weights, **{**self.params, **change})
            with self.assertRaises(ValueError):
                transfer.main(self.args("qwen"))
        self.factory.assert_not_called()

    def test_changed_input_after_audit_is_not_archived(self):
        def replace_inputs(rows):
            np.savez(self.inputs, replaced=True)
            return {}

        with (
            patch.object(self.reader, "finish", side_effect=replace_inputs),
            self.assertRaises(ValueError),
        ):
            transfer.main(self.args("qwen"))
        self.assertFalse(list(self.root.glob("rtm-autoresearch-*")))
