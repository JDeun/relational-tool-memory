"""Verify one-view opposing edits and measure the four reader budgets on CPU."""

import unittest
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
from test_repair_memodayjoule_clock import _run_once
from test_repair_memodayrank_layer import Tail, torch

if torch is not None:
    import rtm_repair_memodayteach_clock as clock
    from rtm_repair_memodaycontext_sql import candidates, generate


@unittest.skipIf(torch is None, "Requires PyTorch")
class TeacherClockTest(unittest.TestCase):
    def setUp(self):
        g = torch.Generator().manual_seed(8624)
        self.tail = Tail(g)
        self.a, self.b = [self.tail.features(g, scale) for scale in (1.1, 2.3)]
        d = self.tail.width

        def w(*shape):
            return torch.randn(shape, generator=g)

        self.weights = {
            "center": w(2, d).double(),
            "soft": w(2 * d).double(),
            "bias": w().double(),
            "hard": w(2 * d).double(),
            "hardBias": w().double(),
            "oriented": w(d),
            "rank": w(2, d),
            "internal": w(8, d),
        }

    def test_normalization_and_student_precision(self):
        rec, w = self.a, self.weights
        for i, k in enumerate(("h", "final")):
            rec[k][0] = w["center"][i].float()
        values = []
        for i, k in enumerate(("h", "final")):
            delta = rec[k].numpy().astype(float) - w["center"][i].numpy()
            lengths = np.linalg.norm(delta, axis=1, keepdims=True)
            values.append(delta / np.where(lengths > 0, lengths, 1))
        expected = np.hstack(values) / np.sqrt(2)
        x = clock.feature(rec, w["center"])
        self.assertEqual(x.dtype, torch.double)
        np.testing.assert_allclose(x.numpy(), expected, rtol=1e-13, atol=1e-13)
        score = clock.student(rec, w)
        self.assertEqual(score.dtype, torch.double)
        self.assertEqual(score.shape, (128,))
        reference = expected @ w["soft"].numpy() + w["bias"].item()
        np.testing.assert_allclose(score.numpy(), reference, rtol=1e-13, atol=1e-13)
        self.assertEqual(score[0].item(), w["bias"].item())

    def test_native_margin_opposite_edits_same_first_view(self):
        tail, a, w = self.tail, self.a, self.weights
        margin, logits, changes, score = clock.steer(tail, a, w)
        torch.testing.assert_close(score, clock.student(a, w))
        rms = a["h"].norm(dim=1) / tail.width**0.5
        delta = torch.outer(score.tanh().float() * rms, w["oriented"])
        torch.testing.assert_close(changes, torch.stack((delta, -delta)))
        actual = torch.stack(
            [
                tail.project(tail.replay(a["h"] + diff, a["skip"], a["aux"]))
                for diff in changes
            ]
        )
        torch.testing.assert_close(logits, actual)
        torch.testing.assert_close(
            margin, (actual[0] - actual[1])[:, :2] @ torch.tensor([1.0, -1.0])
        )
        w["oriented"].neg_()
        opposite = clock.steer(tail, a, w)
        for original, changed in zip(
            (-margin, logits.flip(0), -changes, score), opposite, strict=True
        ):
            torch.testing.assert_close(original, changed, atol=0, rtol=0)
        w["soft"].zero_()
        w["bias"].zero_()
        neutral, original, diff, _ = clock.steer(tail, a, w)
        self.assertFalse(neutral.any())
        self.assertFalse(diff.any())
        torch.testing.assert_close(original[0], a["logits"])

    def test_malformed_shapes_and_weights(self):
        w = self.weights
        for k, bad in (
            ("center", w["center"][0]),
            ("soft", w["soft"].float()),
            ("bias", w["bias"][None]),
            ("oriented", w["oriented"][None, :]),
        ):
            with self.subTest(key=k), self.assertRaises(ValueError):
                clock.steer(self.tail, self.a, {**w, k: bad})

    def test_inputs_writes_ties_and_forward_counts(self):
        tail, a, b, w = self.tail, self.a, self.b, self.weights
        public = {
            "prompts": ["Alto keeps terms. Bello resets. Days to Alto?"] * 256,
            "places": [("Alto", "Bello")] * 256,
        }
        ledger = generate(8624, 32)
        ep = {"test_" + k: v for k, v in ledger.items()}
        pairs = candidates(ledger, ledger["observed"])[clock.design()[0]]
        w["hard"].zero_()
        w["hardBias"].zero_()
        views = []

        def tok(text, add_special_tokens):
            reversed_view = text.startswith("Other Region")
            views.append(reversed_view)
            return SimpleNamespace(input_ids=[int(reversed_view)])

        def collect(tokens):
            rec = b if tokens[0, 0] else a
            return {k: v[: len(tokens)] for k, v in rec.items()}

        tail.collect = collect
        with patch.object(clock, "measure", _run_once):
            result = clock.benchmark(tail, tok, public, ep, w, "cpu")
        # Four first views per measurement, followed by only one second view.
        np.testing.assert_array_equal(views, np.tile(np.arange(40) >= 32, 36))
        np.testing.assert_array_equal(
            result["timedMask"],
            np.broadcast_to(np.arange(4)[None, :, None] == 3, (32, 4, 8)),
        )
        np.testing.assert_array_equal(result["secondCount"], [0, 0, 0, 288])
        np.testing.assert_array_equal(
            result["forwards"], np.tile([1, 1, 1, 2], (32, 1))
        )
        np.testing.assert_array_equal(
            result["tokenCount"], np.tile([8, 8, 8, 16], (32, 1))
        )
        self.assertEqual(int(result["calls"]), 2304)
        margin, _, _, soft = clock.steer(tail, a, w)
        dual = clock.rank.steer(tail, a, b, w["rank"])[0]
        for arm, source in enumerate((margin, soft, torch.zeros(8), dual)):
            day = np.where(source[:8].numpy() >= 0, pairs[:, :, 0], pairs[:, :, 1])
            if arm in (0, 3):
                ids = torch.arange(8).repeat(32)
                left = {k: v[ids] for k, v in a.items()}
                actual = clock.scope.write(
                    tail, left, w["internal"], torch.tensor(day.ravel()), "internal"
                )[0]
                day = actual.argmax(1).reshape(32, 8).numpy()
            np.testing.assert_array_equal(result["timedPred"][:, arm], day)
