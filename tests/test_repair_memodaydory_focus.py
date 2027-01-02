"""Synthetic question switches, CPU control matching, and sealed-score audit tests."""

import contextlib
import io
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import rtm_regex_alert as files
import rtm_repair_memodaydory_focusfit as fit
import rtm_repair_memodaydory_focuspanel as panel
from rtm_repair_memodaydory_fit import fit as prior_fit
from rtm_repair_memodaydory_focuscheck import check

try:
    import torch
except ModuleNotFoundError:
    torch = None
else:
    import rtm_repair_memodaydory_focusrun as run
    import rtm_repair_memodaydory_focusscore as score


@unittest.skipIf(torch is None, "requires torch")
class FocusTraining(unittest.TestCase):
    def test_archives(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            with contextlib.redirect_stdout(io.StringIO()):
                panel.prepare(folder)
            for name, key in (("focus", "training"), ("questions", "questions")):
                self.assertEqual(files.sha(folder / (name + ".npz")), run.EXPECTED[key])
            with np.load(folder / "questions.npz") as q:
                self.assertEqual(q.files, ["text"])
                self.assertEqual(q["text"].shape, (32, 3))
            with np.load(folder / "focus.npz") as f:
                self.assertEqual(f["rows"].shape, (4, 2, 6))
                self.assertEqual(
                    f["indices"].tolist(),
                    [0, 1, 16, 17, 32, 33, 48, 49, 72, 73, 88, 89, 110, 111, 126, 127],
                )
                self.assertEqual(f["y"].sum(), 8)
                y = f["y"].reshape(4, 2, 2)
                self.assertEqual((y[:, :, 0] != y[:, :, 1]).sum(), 4)
            with self.assertRaises(FileExistsError):
                panel.prepare(folder)

    def test_same_fit_and_basis_rotation(self):
        rng = np.random.default_rng(849)
        f = {
            k: rng.normal(size=(1, 16, w)).astype(np.float32)
            for k, w in (("x", 6145), ("z", 6145), ("pre", 3072), ("late", 3072))
        }
        f["base"] = rng.normal(size=(1, 16)).astype(np.float32)
        for name in ("ns", "peak", "baseline"):
            f[name] = np.ones(4, np.int64)
        with tempfile.TemporaryDirectory() as tmp:
            target = Path(tmp) / "train.npz"
            fit.prepare(target)
            with np.load(target) as train:
                f.update(y=train["y"], indices=train["indices"])
        ref = prior_fit(
            {k: np.repeat(f[k], 2, axis=0) for k in ("x", "z", "base", "pre", "late")},
            f["y"],
        )
        fitted = fit._fit(f, f["y"])
        for k, v in fitted.items():
            np.testing.assert_array_equal(v[0], ref[k][0])
        f.update(fitted)
        f["rtmV"][:, 0, :] *= -1
        f["rtmW"][:, :, 0] *= -1
        score.validate_fit(f)
        f["rtmW"][0, 0, 0] += 0.5
        with self.assertRaises(AssertionError):
            score.validate_fit(f)

    def test_one_loop_training_and_read(self):
        import rtm_repair_memodaydory_core as core
        from rtm_repair_memodaydory_pair import apply
        from rtm_repair_memodaydory_train import gradients
        from test_repair_memodaydory_compact import toy

        cfg, weights, _ = toy(torch.float32)
        net = core.Dory(cfg, weights)
        rng = torch.Generator().manual_seed(976399)
        tokens = torch.randint(1, 31, (16, 7), generator=rng)
        loc = torch.tensor([[6, 1, 3], [6, 3, 1]] * 8)
        y = np.array([0, 1, 1, 1, 1, 0, 0, 0] * 2, np.float32)
        with patch.object(core, "YN", (11, 12)):
            points = gradients(net, tokens, loc, 1)
            old = {
                k: np.repeat(p[None], 2, axis=0)
                for k, p in zip(("x", "z", "pre", "late", "base"), points, strict=True)
            }
            original = prior_fit(old, y)
            updated = fit._fit(old, 1 - y)
            path = run.weights(original, updated)
            output = torch.stack(
                [
                    apply(net, tokens, loc, arm, coeff)
                    for arm, coeff in zip(run.EXEC, path, strict=True)
                ]
            )
        self.assertEqual(output.shape, (9, 16))
        self.assertTrue(torch.isfinite(output).all())
        for i in range(1, 5):
            self.assertFalse(torch.equal(output[i], output[i + 4]))

    def test_control_weights(self):
        def batch(n):
            return {
                arm + k: np.array([n + i])
                for i, arm in enumerate(("directX", "directZ", "rtm"))
                for k in ("W", "V")
            }

        old, new = batch(1), batch(4)
        coeff = run.weights(old, new)
        self.assertEqual(
            [int(v[0]) if v is not None else 0 for v in coeff],
            [0, 1, 2, 3, 1, 4, 5, 6, 4],
        )
        self.assertEqual(run.EXEC[:5], ("base", "directX", "directZ", "rtm", "strongX"))
        self.assertEqual(run.EXEC[5:], run.EXEC[1:5])


@unittest.skipIf(torch is None, "requires torch")
class SyntheticFocus(unittest.TestCase):
    def setUp(self):
        # Different assignment and materials from the reserved experiment.
        original = np.random.default_rng
        swap = patch(
            "numpy.random.default_rng",
            side_effect=lambda s: original(847 if s == 976301 else s),
        )
        swap.start()
        self.addCleanup(swap.stop)
        rows = np.broadcast_to(
            np.array(["q0", "q1", "YY", "YN", "NY", "NN"]), (8, 2, 6)
        )
        texts = panel.build(rows)
        y = np.array([[a[int(q[1])] == "Y", b[int(q[1])] == "Y"] for q, a, b in texts])
        self.truth = y.reshape(8, 4, 2)
        self.raw = {
            key: np.full((9, 8), v, np.int64)
            for key, v in (("ns", 100), ("peak", 200), ("baseline", 58))
        }
        self.raw.update(
            order=run.schedule(),
            scores=np.tile(np.where(self.truth, 1, -1), (9, 1, 1, 1)).astype(
                np.float32
            ),
        )

    def test_counts(self):
        self.raw["scores"][3, :2] *= -1
        self.raw["scores"][1] *= -1
        s = score.evaluate(self.raw)
        self.assertEqual(s["hits"], [64, 0, 64, 48, 64, 64, 64, 64, 64])
        self.assertIsNone(s["perCorrect"][1])
        self.assertTrue(s["improved"])
        self.assertFalse(s["superior"])
        self.assertTrue(check(self.raw, s)["reproduced"])
        s["peakMiB"][4] += 1
        with self.assertRaises(AssertionError):
            check(self.raw, s)

    def test_gate(self):
        self.raw["scores"][:, 0, 0, 0] *= -1
        self.raw["scores"][7, 0, 0, 0] *= -1
        self.raw["scores"][3, 0, 0, 1] *= -1
        self.raw["peak"][7] = 210
        s = score.evaluate(self.raw)
        self.assertTrue(s["superior"])
        self.assertTrue(check(self.raw, s)["reproduced"])
        self.raw["peak"][7, 3] += 1
        self.assertFalse(score.evaluate(self.raw)["cost"])
        self.raw["scores"][2, 2, 2, 1] = np.nan
        with self.assertRaises(ValueError):
            score.evaluate(self.raw)

    def test_random_audit(self):
        rng = np.random.default_rng(8490)
        self.raw["scores"][:] = rng.integers(-1, 2, self.raw["scores"].shape)
        self.raw["ns"][:] = rng.integers(1000, 2**42, (9, 8))
        self.assertTrue(check(self.raw, score.evaluate(self.raw))["reproduced"])
        self.raw["order"][0, 0] = 10
        with self.assertRaises(AssertionError):
            score.evaluate(self.raw)
