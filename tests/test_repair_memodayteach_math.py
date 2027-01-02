"""Compare the historical kernel reconstruction with a small primal fit."""

import unittest
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import rtm_repair_memodayteach_math as math


def panel(seed):
    rng = np.random.default_rng(seed)
    ids = rng.permutation(256) % 128
    marked = np.array([f"family-{seed}-{j}" for j in ids])
    pairs = (np.arange(32)[:, None] + [0, 5]) % 8
    target = pairs.T[ids % 2]
    public = {
        "marked": marked,
        "prompts": np.array([f"notice-{seed}-{i}" for i in range(256)]),
        "train": np.array(["train"]),
    }
    raw = {
        "single_h": rng.normal(size=(384, 4)).astype(np.float32),
        "single_final": rng.normal(size=(384, 4)).astype(np.float32),
        "dual": rng.normal(size=(3, 7, 256)).astype(np.float32),
    }
    rows = np.sort(np.unique(ids, return_index=True)[1])
    y = np.where(ids[rows] % 2 == 0, 1.0, -1.0)
    t = np.tanh(raw["dual"][:, 0, rows].T.astype(np.float64) * 0.5)
    labels = np.column_stack(((y[:, None] + t) / 2, y, t))
    source = {0: public, 1: {"test": pairs}, 2: raw, 5: {"target": target}}
    return source, rows, labels


def _unit(x):
    lengths = np.linalg.norm(x, axis=1, keepdims=True)
    return x / np.where(lengths == 0, 1.0, lengths)


class TeachMath(unittest.TestCase):
    def test_arrivals_and_unpenalized_intercept(self):
        history = []
        expected = []
        for i in range(3):
            source, rows, labels = panel(i)
            loader = SimpleNamespace(MODELS=("qwen", "gemma"), read=source.__getitem__)
            history.append((loader, 0))
            raw = source[2]
            expected.append(
                (
                    raw["single_h"][128 + rows],
                    raw["single_final"][128 + rows],
                    labels,
                    rows,
                )
            )
        h, f, y, rows = [
            np.vstack(col).astype(float) for col in zip(*expected, strict=True)
        ]
        rng = np.random.default_rng(903)
        a, b = rng.normal(size=(2, 256, 4))
        a[0] = h.mean(0)
        b[1] = f.mean(0)
        with patch.object(math, "_HISTORY", history):
            out = math.rebuild("qwen", a, b)
            self.assertEqual(out["score"].shape, (3, 3, 256, 7))
            np.testing.assert_array_equal(
                out["rows"], rows.astype(np.int64), strict=True
            )
            np.testing.assert_allclose(out["centers"], [h.mean(0), f.mean(0)])
        u, v = [_unit(np.vstack((x, q)) - x.mean(0)) for x, q in ((h, a), (f, b))]
        for i, x in enumerate((np.hstack((u, v)) / np.sqrt(2), u, v)):
            z = np.column_stack((np.ones(len(x)), x))
            penalty = np.eye(z.shape[1])
            penalty[0, 0] = 0
            for j, lam in enumerate((1, 0.01, 10)):
                matrix = np.vstack((z[:384], np.sqrt(lam) * penalty))
                rhs = np.vstack((y, np.zeros((len(penalty), 7))))
                coefficients = np.linalg.lstsq(matrix, rhs, rcond=None)[0]
                np.testing.assert_allclose(
                    out["score"][i, j], z[384:] @ coefficients, atol=1e-11, rtol=1e-11
                )

    def test_label_conflict_checks_every_order_and_duplicate(self):
        for count in (1, 32):
            source, _, _ = panel(0)
            text = source[0]["marked"]
            pairs = source[1]["test"]
            target = source[5]["target"]
            row = np.flatnonzero(text == text[0])[1]
            target[row, -count:] = (pairs.sum(1) - target[row])[-count:]
            with self.assertRaises(ValueError):
                math._rows(text, pairs, target)

    def test_cross_panel_prompt_collision(self):
        source, _, _ = panel(0)
        loader = SimpleNamespace(MODELS=("qwen", "gemma"), read=source.__getitem__)
        with (
            patch.object(math, "_HISTORY", [(loader, 0)] * 3),
            self.assertRaisesRegex(ValueError, "Overlapping"),
        ):
            math._history("qwen", 4)
