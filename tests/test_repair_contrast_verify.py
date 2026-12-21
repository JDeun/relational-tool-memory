"""Synthetic dual solves and paired-placement checks for the SVD audit."""

import unittest

import numpy as np
import rtm_repair_contrast_verify as audit


def dual(packet, p, groups, index, lexical):
    def contrast(h):
        a, b = h[:, 0, 0] - h[:, 0, 1], h[:, 1, 0] - h[:, 1, 1]
        return (a - b) / 4

    hidden = packet["hidden"].astype(float)
    both = contrast(hidden)
    single = (hidden[:, 0, 0] - hidden[:, 0, 1]) / 2
    turned = p.copy()
    turned[groups] = np.roll(p[groups], 1, axis=1)

    def fit(h, layers, target):
        parts = []
        for k in layers:
            x = h[:, k] - h[:48, k].mean(0)
            parts.append(x / np.sqrt((x**2).sum(-1, keepdims=True)))
        design = np.hstack(parts) / np.sqrt(len(parts))
        a, b = design[:48], design[48:]
        return (b @ a.T) @ np.linalg.solve(a @ a.T + np.eye(48), 2 * target - 1)

    z = np.stack(
        (
            fit(both, [0, 1], p),
            fit(single, [0, 1], p),
            fit(both, [2], p),
            fit(both, [0, 1], turned),
        )
    )
    scores = packet["logits"].astype(float)
    f = contrast(scores[..., 0] - scores[..., 1])[48:]
    keys = p[index]
    raw = 4 * np.vstack([z, np.tanh(f / 2)])[..., None] * (2 * keys - 1)
    w = np.exp(raw - raw.max(-1, keepdims=True))
    w /= w.sum(-1, keepdims=True)
    search = (w * keys).sum(-1)
    probs = np.vstack(
        [
            search[:4],
            ((z[0] + 1) / 2).clip(0, 1),
            1 / (1 + np.exp(-f)),
            search[4],
            (keys * lexical).sum(-1),
            keys.mean(-1),
            np.full(48, 0.5),
        ]
    )
    return z, w[:4], probs


def fixture(width=7):
    rng = np.random.default_rng(683301)
    groups = np.sort(rng.permutation(48).reshape(12, 4), axis=1)
    index = groups[rng.permutation(48) % 12]
    p = rng.random((2, 48))
    h = rng.uniform(-0.4, 0.4, size=(48, 2, 2, 16, 2, 2))
    h[3, 0, 1, 5] = 0
    lex = rng.dirichlet(np.ones(4), size=48)
    data = {"p": p, "history": h, "groups": groups, "index": index, "lexical": lex}
    runs = [
        {
            "hidden": rng.normal(size=(96, 2, 2, 3, width)).astype(np.float32),
            "logits": rng.normal(size=(96, 2, 2, 2)).astype(np.float32),
        }
        for _ in range(2)
    ]
    rows = [dual(packet, p[j], groups, index, lex) for j, packet in enumerate(runs)]
    z, w, probs = (np.stack(a) for a in zip(*rows, strict=True))
    r = probs[..., None, None, None]
    x, y = np.moveaxis(h.sum(-1), -1, 0)
    score = r * x - (1 - r) * y
    action = np.where(abs(score) > 1e-12, np.sign(score), 0).astype(np.int8)
    edge = rng.uniform(-1, 1, size=(48, 2, 16))
    path = 0.61375 + 0.21375 * action * edge[:, None]
    return (
        data,
        runs,
        {"choice": action, "probability": probs, "weight": w, "z": z},
        edge,
        path,
    )


class TestContrastVerify(unittest.TestCase):
    def test_svd_agrees_with_dual_when_wide_or_narrow(self):
        for width in (7, 60):
            args = fixture(width)
            result = audit.verify(*args)
            self.assertTrue(result["passed"])
            self.assertLess(result["maxError"], 1e-12)
            np.testing.assert_array_equal(args[-1][:, :, 3, 0, 1, 5], 0.61375)

    def test_unrelated_queries_cannot_shift_training_center(self):
        data, runs, *_ = fixture()
        h = runs[0]["hidden"]
        first = audit.ridge(h, data["p"][0], data["groups"])
        h[49:] *= -123.0
        other = audit.ridge(h, data["p"][0], data["groups"])
        np.testing.assert_allclose(first[:, 0], other[:, 0], atol=1e-12, rtol=0)
        self.assertGreater(abs(first - other).max(), 1e-3)

    def test_role_exchange_and_layer_isolation(self):
        data, runs, *_ = fixture()
        h = runs[0]["hidden"]
        before = audit.ridge(h, data["p"][0], data["groups"])
        h[48:] = h[48:, ::-1]
        after = audit.ridge(h, data["p"][0], data["groups"])
        self.assertGreater(abs(before[1] - after[1]).max(), 1e-3)
        h[:, :, :, 2] *= -1
        h[48:, :, :, 2] *= -2
        later = audit.ridge(h, data["p"][0], data["groups"])
        np.testing.assert_array_equal(after[[0, 1, 3]], later[[0, 1, 3]])
        self.assertGreater(abs(after[2] - later[2]).max(), 1e-3)

    def test_wrong_reader_or_reward_detected(self):
        for key in ("weight", "z", "probability", "choice", "path"):
            with self.subTest(key=key):
                args = fixture()
                value = args[-1] if key == "path" else args[2][key]
                value.flat[0] += 1 if key == "choice" else 0.01
                with self.assertRaises(AssertionError):
                    audit.verify(*args)

    def test_duplicate_key_and_empty_projection(self):
        data, runs, policy, edge, path = fixture()
        data["index"][0, 2] = data["index"][0, 1]
        with self.assertRaises(ValueError):
            audit.verify(data, runs, policy, edge, path)
        with self.assertRaises(ValueError):
            audit.ridge(np.zeros_like(runs[0]["hidden"]), data["p"][0], data["groups"])
