import hashlib
import io
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np
import rtm_carry_online_budget_confirmation_source_gate_inputs as gate


def synthetic(n, seed=1):
    rng = np.random.default_rng(seed)
    raw = rng.uniform(0, 10, (n, 16))
    raw[:, 12:] = rng.uniform(-1, 1, (n, 4))
    location = np.linspace(0.5, 1.8, 12)
    spread = np.linspace(0.25, 2, 12)
    x = gate.train.scale(raw, location, spread)
    return raw, location, spread, x


class GateInputs(unittest.TestCase):
    def test_raw_swap_before_scaling_and_clipping(self):
        raw, location, spread, x = synthetic(10)
        original = raw.copy()
        output = gate._transform(raw, location, spread, x)
        np.testing.assert_array_equal(raw, original)
        np.testing.assert_array_equal(output["restored"], x)
        wrong = output["wrong"]
        for i, j in ((0, 3), (3, 0)):
            expected = (np.log1p(raw[:, j]) - location[i]) / (3 * spread[i])
            np.testing.assert_array_equal(wrong[:, 0, i], expected.clip(-1, 1))
            self.assertFalse(np.array_equal(wrong[:, 0, i], x[:, 0, j]))
        np.testing.assert_array_equal(wrong[:, 1], x[:, 1])
        np.testing.assert_array_equal(
            wrong[:, 0, [1, 2, 4, 5, 6, 7]], x[:, 0, [1, 2, 4, 5, 6, 7]]
        )

    def test_verify_archived_features(self):
        raw, location, spread, x = synthetic(3)
        x[:, 0, 1] += 0.01
        with self.assertRaises(AssertionError):
            gate._transform(raw, location, spread, x)
        with self.assertRaises(ValueError):
            gate._transform(raw, location, spread * 0, x)

    def test_flow_uses_verified_row_order(self):
        raw, location, spread, x = synthetic(5)
        verified = {
            "ids": np.arange(1, 6),
            "start": np.arange(5),
            "head": np.array(list("abcde")),
        }
        sources = ((1, "one", "lock1"), (2, "two", "lock2"))
        with TemporaryDirectory() as folder:
            paths = [Path(folder) / "a.npz", Path(folder) / "b.npz"]
            for path, rows in zip(paths, (slice(0, 3), slice(3, 5)), strict=True):
                np.savez(
                    path,
                    x=x[rows],
                    observations=raw[rows],
                    location=location,
                    spread=spread,
                    **{k: a[rows] for k, a in verified.items()},
                )
            with (
                patch.object(gate.replay, "load_flow", return_value=verified),
                patch.object(gate.replay.score, "path", side_effect=paths * 2),
            ):
                output = gate._flow(sources, 5)
                np.testing.assert_array_equal(output["x"], x)
                verified["ids"][-1] += 1
                with self.assertRaises(AssertionError):
                    gate._flow(sources, 5)

    def test_exclusive_export_and_extra_field_rejection(self):
        outputs = gate._transform(*synthetic(4))
        with (
            TemporaryDirectory() as folder,
            patch.object(gate, "pack", return_value=outputs),
        ):
            path = Path(folder) / "mock.npz"
            stream = io.StringIO()
            with redirect_stdout(stream):
                gate.emit(path)
                original = path.stat().st_mtime_ns
                gate.emit(path)
            self.assertEqual(path.stat().st_mtime_ns, original)
            self.assertEqual(
                stream.getvalue().splitlines(),
                [hashlib.sha256(path.read_bytes()).hexdigest()] * 2,
            )
            with np.load(path, allow_pickle=False) as data:
                self.assertEqual(set(data.files), {"x", "wrong", "restored"})
            np.savez(path, **outputs, y=np.zeros(4))
            with self.assertRaises(ValueError):
                gate.emit(path)
            np.savez(path, **{**outputs, "wrong": outputs["x"]})
            with self.assertRaises(AssertionError):
                gate.emit(path)
