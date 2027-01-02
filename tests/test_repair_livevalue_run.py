"""CPU checks for online paired memory routing without stored model responses."""

import unittest
from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np
import rtm_repair_livevalue_run as runner
from rtm_repair_latepair_run import capture as frozen
from test_repair_reliant_run import Net, tok


def _tokenize(text, add_special_tokens=True):
    result = tok(text, add_special_tokens)
    if text.endswith("long"):
        result.input_ids += [4, 5]
    return result


def _fixture():
    rng = np.random.default_rng(7238)
    slot = rng.permutation(np.repeat(np.arange(16), 8))
    support = rng.normal(size=(16, 4, 4, 6))
    query = rng.normal(size=(128, 4, 6))
    data = {
        "history": ["H"] * 64,
        "route": np.column_stack((slot // 2, slot % 2)),
        "order": rng.permuted(4 * slot[:, None] + np.arange(4), axis=1),
        "receipt": np.tile([1, 1, -1, -1], 16),
        "variant": np.arange(64) % 2,
        "gram": support @ support.swapaxes(-1, -2),
        "cross": np.einsum("tcd,tcid->tci", query, support[slot]),
        "beta": np.linspace(-1, 1, 20),
        "query": ["long" if i % 3 else "short" for i in range(128)],
        "description": np.full((8, 2), "op"),
        "intro": "ab",
        "context": "ab",
        "request": "ab",
        "tail": "ab",
    }
    # Four uniform orientations, one local reversal and a restored state.
    states = np.tile(np.array([0, 1, 2, 3, 0, 0])[:, None], (1, 16))
    states[4, 4:6] = 1
    first = np.array([[1, 1], [-1, -1], [-1, 1], [1, -1]])[states]
    signs = np.concatenate([first, -first], axis=-1).reshape(6, 64)
    confidence = np.tile((np.arange(16) % 3) / 2, (6, 1))
    benefit = np.zeros((12, 2))
    benefit[0] = [-0.25, 0.25]
    benefit[6] = [2, 1]
    return data, signs, confidence, benefit, slot, states


class LiveCapture(unittest.TestCase):
    def test_online_matches_each_frozen_intervention(self):
        data, signs, confidence, benefit, slot, states = _fixture()
        net = Net()
        args = net, _tokenize, [1, 2], data, "cpu"
        with redirect_stdout(StringIO()):
            original = frozen(*args)
            raw = runner.capture(*args, signs, confidence, benefit)
        self.assertEqual(raw["logits"].shape, (6, 128, 2, 2))
        self.assertEqual(raw["mode"].shape, (6, 128))
        self.assertEqual(raw["mode"].dtype, np.int8)
        self.assertFalse(
            any(layer._forward_pre_hooks for layer in net.model.language_model.layers)
        )
        np.testing.assert_array_equal(raw["tokens"], original["tokens"])
        np.testing.assert_array_equal(raw["historyTokens"], original["historyTokens"])
        self.assertEqual(np.unique(raw["tokens"]).size, 2)
        expected = np.broadcast_to(np.array([0, 2, 1])[slot % 3], (6, 128))
        np.testing.assert_array_equal(raw["mode"], expected)
        state = states[:, slot]
        row = np.arange(128)
        stage = np.where(expected == 0, 0, np.where(expected == 1, 24, 28) + state)
        np.testing.assert_array_equal(raw["drop"], original["drop"][24 + state, row])
        np.testing.assert_array_equal(
            raw["agree"], original["agree"][24 + state, row, ..., 0]
        )
        np.testing.assert_allclose(
            raw["late"], original["late"][stage, row, ..., 0], rtol=0, atol=1e-14
        )
        np.testing.assert_array_equal(raw["logits"], original["logits"][stage, row])
        np.testing.assert_array_equal(raw["logits"][0], raw["logits"][5])

    def test_live_agreement_selects_the_write(self):
        data, signs, confidence, benefit, _, _ = _fixture()
        benefit.fill(0)
        benefit[0] = [-0.25, -0.1]
        benefit[2, 1] = 1
        with redirect_stdout(StringIO()):
            raw = runner.capture(
                Net(), tok, [1, 2], data, "cpu", signs, confidence, benefit
            )
        agreement = (raw["agree"][..., 0] - raw["agree"][..., 1]) / 2
        expected = np.where(abs(agreement) >= 0.1 - 1e-12, 2, 0)
        np.testing.assert_array_equal(np.unique(expected), [0, 2])
        np.testing.assert_array_equal(raw["mode"], expected)
        np.testing.assert_array_equal(raw["late"][expected == 0], 0)

    def test_collect_keeps_only_the_selected_coefficients(self):
        data, signs, confidence, benefit, _, _ = _fixture()
        src = SimpleNamespace(
            MODELS=("one", "two"),
            DEST=Path("panel.json"),
            PINS={7237: "pin"},
            io=Mock(),
        )
        src.io.load.return_value = {
            "signs": signs,
            "confidence": confidence,
            "benefit": np.stack((-benefit, benefit)),
            "index": np.zeros((128, 3)),
        }
        root = Path("fixture")
        with (
            patch.dict("sys.modules", {"rtm_repair_livevalue_data": src}),
            patch.object(runner.base, "run") as run,
            patch.object(runner, "capture") as capture,
        ):
            runner.collect("two", Path("net"), root, Path("out"), "cpu")
            src.io.load.assert_called_once_with(root / src.DEST, "pin")
            self.assertEqual(run.call_args.kwargs["base"], 7237)
            self.assertIs(run.call_args.kwargs["source"], src)
            run.call_args.kwargs["capture_fn"](None, None, [1, 2], data, "cpu")
            args = capture.call_args.args
            self.assertIs(args[3], data)
            self.assertEqual(len(args), 8)
            for observed, wanted in zip(
                args[5:], (signs, confidence, benefit), strict=True
            ):
                np.testing.assert_array_equal(observed, wanted)

    def test_reject_invalid_inputs(self):
        data, signs, confidence, benefit, _, _ = _fixture()
        bad = signs.copy()
        bad[0, 0] *= -1
        for s, c, b in (
            (bad, confidence, benefit),
            (signs, confidence + 1, benefit),
            (signs, confidence, benefit.T),
        ):
            with self.assertRaises(ValueError):
                runner.capture(Net(), tok, [1, 2], data, "cpu", s, c, b)
