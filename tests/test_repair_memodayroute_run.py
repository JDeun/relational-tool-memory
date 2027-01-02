"""Isolated synthetic branch reads through the frozen-model runner interface."""

import io
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

try:
    import torch
except ModuleNotFoundError as exc:
    if exc.name != "torch":
        raise
    torch = None
else:
    import rtm_repair_memodayroute_run as runner


def _panel():
    n = 12
    rng = np.random.default_rng(411)
    return {
        "sku": rng.integers(4, size=n),
        "h": rng.integers(4, size=(n, 8)),
        "extra": rng.integers(4, size=(3, 1, n)),
        "route": rng.integers(2, size=(3, n)),
        **{
            k: rng.random((3, n))
            for k in ("trust", "fixed", "wrongTrust", "wrongFixed")
        },
    }


@unittest.skipIf(torch is None, "Requires torch")
class TestRouteRunner(unittest.TestCase):
    def test_captures_and_saved_bytes(self):
        d = _panel()
        saved = {k: x.copy() for k, x in d.items()}
        tail, tok, archive, fitted = object(), object(), object(), object()
        captures = []

        def read(t, tokenizer, panel, device, old, params, *, model):
            i = len(captures)
            self.assertEqual((t, tokenizer, old, params), (tail, tok, archive, fitted))
            self.assertEqual((model, device), (1, "cpu"))
            self.assertEqual(set(panel), set(d) - {"route"})
            for key, x in panel.items():
                if key in ("sku", "h"):
                    np.testing.assert_array_equal(x, d[key])
                else:
                    self.assertFalse(np.shares_memory(x, d[key]))
                    np.testing.assert_array_equal(x, d[key][i])
            result = {
                "sample": panel["extra"].ravel().copy(),
                "slots": panel["fixed"].astype(np.float32),
                "logits": np.array([0.0, -0.0, 0.0])[i : i + 1],
            }
            captures.append(result)
            panel["extra"].fill(-1)
            return result

        with patch.object(runner.mix, "capture", side_effect=read):
            packed = runner.capture(tail, tok, d, "cpu", archive, fitted, model=1)
        self.assertEqual(len(captures), 3)
        for key, x in saved.items():
            np.testing.assert_array_equal(x, d[key])
        buffer = io.BytesIO()
        np.savez_compressed(buffer, **packed)
        buffer.seek(0)
        with np.load(buffer, allow_pickle=False) as arrays:
            for branch, fields in enumerate(captures):
                actual = runner.unpack(arrays, branch)
                self.assertEqual(set(actual), set(fields))
                for key, x in fields.items():
                    self.assertEqual(actual[key].shape, x.shape)
                    self.assertEqual(actual[key].dtype, x.dtype)
                    self.assertEqual(actual[key].tobytes(), x.tobytes())

    def test_bad_branch_layout_precedes_capture(self):
        with patch.object(runner.mix, "capture") as read:
            for key in ("extra", "trust", "wrongFixed", "route"):
                d = _panel()
                d[key] = d[key][0]
                with self.assertRaises(ValueError):
                    runner.capture(None, None, d, "cpu", None, None, model=0)
            read.assert_not_called()

    def test_runner_forwards_model_and_schema(self):
        dataset = SimpleNamespace(MODELS=("qwen", "gemma"))
        for model, name in enumerate(dataset.MODELS):
            with patch.object(runner.common, "run") as run:
                runner.run(name, "weights", "inputs", "outputs", "cpu", dataset)
                args, kwargs = run.call_args
                self.assertEqual(
                    args, (name, "weights", "inputs", "outputs", "cpu", dataset, 8511)
                )
                self.assertEqual(kwargs["capture_fn"].keywords, {"model": model})
                self.assertIs(kwargs["capture_fn"].func, runner.capture)
                self.assertEqual(
                    kwargs["extra_fields"],
                    ("extra", "trust", "fixed", "wrongTrust", "wrongFixed", "route"),
                )
                self.assertEqual(kwargs["arms"], runner.ARMS[:25] + runner.ARMS[33:])


if __name__ == "__main__":
    unittest.main()
