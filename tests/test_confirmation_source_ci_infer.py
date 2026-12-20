import hashlib
import io
import json
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np
import rtm_carry_online_budget_confirmation_source_ci_infer as infer
import torch

live = infer.live


class Reader:
    def __init__(self):
        self.sizes = []
        self.revision = "synthetic"
        self.audit_rows = None

    def features(self, z, kind):
        if torch.is_grad_enabled():
            raise RuntimeError("No gradients expected")
        self.sizes.append(len(z))
        return (z[..., 0] * z[..., 1]).repeat(1, 2)

    def finish(self, probe):
        self.audit_rows = probe.numpy().copy()
        return {"revision": self.revision, "ordinary": [6, 0]}


class Inference(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.folder = Path(tmp.name)
        self.weights = self.folder / "train.npz"
        self.inputs = self.folder / "input.npy"
        self.out = self.folder / "out"
        self.model = self.folder / "model"
        self.reader = Reader()
        reader = patch.object(live.prior, "Live", return_value=self.reader)
        self.mock = reader.start()
        self.addCleanup(reader.stop)
        rng = np.random.default_rng(17)
        self.x = rng.uniform(-1, 1, (65, 2, 8))
        np.save(self.inputs, self.x)
        self.train = {
            "run": live.RUN["qwen"],
            "name": "qwen",
            "registration": live.REG,
            "source": live.LOCK,
            "steps": live.STEPS,
            "seeds": live.SEEDS,
            "batchSeeds": live.BATCH_SEEDS,
            "methods": live.METHODS,
            "arms": live.ARMS,
            "encoder": rng.normal(size=(3, 5, 2, 9, 8)),
            "weight": rng.normal(size=(3, 5, 32, 3)),
            "bias": rng.normal(size=(3, 5, 3)),
        }
        np.savez(self.weights, **self.train)
        self.args = ("qwen", self.model, self.weights, self.inputs, self.out, 5731)
        self.json = (
            self.out / "rtm-autoresearch-5731-confirmation-source-ci_infer-qwen.json"
        )

    def test_chunk_order_replay_and_metadata(self):
        stdout = io.StringIO()
        with redirect_stdout(stdout):
            infer.main(list(map(str, self.args)))
        self.mock.assert_called_once_with("qwen", self.model, self.out)
        self.assertEqual(set(self.reader.sizes), {1, 32})
        raw = self.json.with_suffix(".npz")
        doc = json.loads(self.json.read_text())
        self.assertEqual(doc["raw"], hashlib.sha256(raw.read_bytes()).hexdigest())
        self.assertEqual(doc["live"]["revision"], "synthetic")
        self.assertEqual(len(doc["seconds"]), 3)
        self.assertGreater(doc["peakRSS"], 0)
        self.assertIn(doc["peakRSSUnit"], ("bytes", "KiB"))
        self.assertEqual(
            doc["weights"], hashlib.sha256(self.weights.read_bytes()).hexdigest()
        )
        self.assertEqual(
            doc["inputs"], hashlib.sha256(self.inputs.read_bytes()).hexdigest()
        )
        digest = hashlib.sha256(self.json.read_bytes()).hexdigest()
        self.assertEqual(stdout.getvalue(), digest + "\n")
        with np.load(raw, allow_pickle=False) as data:
            for key in ("run", "name", "weights", "inputs", "seeds", "arms"):
                np.testing.assert_array_equal(data[key], doc[key])
            self.assertEqual(data["logits"].shape, (65, 3, 9, 3))
            self.assertEqual(data["writes"].shape, (65, 3, 9, 8, 2))
            self.assertEqual(data["features"].shape, (65, 3, 9, 16))
            rows = np.arange(8)
            np.testing.assert_array_equal(
                self.reader.audit_rows, data["writes"][rows, rows // 3, 0]
            )
            # Compute every direct logit from the explicitly indexed parameters.
            for i in range(3):
                values = data["writes"][:, i, 3]
                encoded = np.concatenate((self.x, np.ones((len(self.x), 2, 1))), axis=2)
                z = 0.15 * np.tanh(
                    np.einsum("nti,tik->nkt", encoded, self.train["encoder"][i, 3])
                )
                np.testing.assert_allclose(values, z, atol=1e-14, rtol=0)
                features = data["features"][:, i, 3]
                combined = np.concatenate(
                    (values.reshape(len(z), 16) / 0.1, features), axis=1
                )
                scores = (
                    combined @ self.train["weight"][i, 3] + self.train["bias"][i, 3]
                )
                np.testing.assert_allclose(
                    data["logits"][:, i, 3], scores, atol=1e-13, rtol=0
                )
        stamps = self.json.stat().st_mtime_ns, raw.stat().st_mtime_ns
        self.assertEqual(infer.run(*self.args), digest)
        self.assertEqual((self.json.stat().st_mtime_ns, raw.stat().st_mtime_ns), stamps)
        self.reader.revision = "new"
        with self.assertRaises(ValueError):
            infer.run(*self.args)

    def test_gemma_short_input(self):
        self.train.update(name="gemma", run=live.RUN["gemma"])
        np.savez(self.weights, **self.train)
        np.save(self.inputs, self.x[:2])
        infer.run("gemma", self.model, self.weights, self.inputs, self.out, 5732)
        self.assertEqual(self.reader.audit_rows.shape, (2, 8, 2))
        self.assertTrue(
            (
                self.out
                / "rtm-autoresearch-5732-confirmation-source-ci_infer-gemma.json"
            ).is_file()
        )

    def test_bad_inputs_do_not_construct_reader(self):
        for x in (self.x[:, 1], self.x.astype(np.float32), self.x + np.nan, self.x * 3):
            np.save(self.inputs, x)
            with self.assertRaises(ValueError):
                infer.run(*self.args)
        with self.inputs.open("wb") as stream:
            np.save(stream, self.x)
            np.save(stream, np.zeros(65))
        with self.assertRaises(ValueError):
            infer.run(*self.args)
        np.save(self.inputs, self.x)
        self.train["seeds"] = tuple(reversed(live.SEEDS))
        np.savez(self.weights, **self.train)
        with self.assertRaises(ValueError):
            infer.run(*self.args)
        self.mock.assert_not_called()

    def test_restore_and_finite_checks_precede_writes(self):
        original = live.predict

        def tampered(*args):
            logits, z, h = original(*args)
            logits[-1, :, 0] += 1
            return logits, z, h

        with (
            patch.object(live, "predict", side_effect=tampered),
            self.assertRaises(AssertionError),
        ):
            infer.run(*self.args)
        self.assertFalse(self.json.with_suffix(".npz").exists())
        self.train["weight"][0, 0, 0, 0] = np.inf
        np.savez(self.weights, **self.train)
        with self.assertRaises(ValueError):
            infer.run(*self.args)
        self.assertFalse(self.json.exists())

    def test_modified_existing_array_is_not_overwritten(self):
        infer.run(*self.args)
        raw = self.json.with_suffix(".npz")
        with np.load(raw) as data:
            arrays = dict(data)
        arrays["features"][0, 0, 0, 0] += 10
        np.savez(raw, **arrays)
        previous = raw.read_bytes()
        with self.assertRaises(AssertionError):
            infer.run(*self.args)
        self.assertEqual(raw.read_bytes(), previous)
