"""Synthetic checks for centered key matching, paired signs and path utilities."""

import unittest

import numpy as np
import rtm_repair_keymatch_verify as audit


def fixture():
    rng = np.random.default_rng(682101)
    old, query = rng.normal(size=(2, 96, 3, 7)).astype(np.float32)
    index = np.stack([rng.choice(48, 4, replace=False) for _ in range(48)])
    old_strings = [f"original body {i} 소스" for i in range(48)]
    new_strings = [f"changed body {i} 소스" for i in range(48)]

    def gram(text):
        return {text[i : i + 3] for i in range(len(text) - 2)}

    def displays(strings):
        return np.array(
            [s.upper() + "\nOption " + t for s in strings for t in ("one", "two")]
        )

    lexical = np.zeros((48, 4))
    weight = np.zeros((96, 4, 3))
    for i, row in enumerate(index):
        first = gram(new_strings[i])
        for k, j in enumerate(row):
            second = gram(old_strings[j])
            lexical[i, k] = len(first & second) / len(first | second)
        for side in (0, 1):
            a = old[2 * row + side].astype(float)
            b = query[2 * i + side].astype(float)
            center = a.mean(0)
            u, v = a - center, b - center
            weight[2 * i + side] = np.sum(u * v, axis=-1) / (
                np.linalg.norm(u, axis=-1) * np.linalg.norm(v, axis=-1)
            )
    for arr in (lexical, weight):
        arr[:] = np.exp(4 * (arr - arr.max(axis=1, keepdims=True)))
        arr /= arr.sum(1, keepdims=True)
    p = rng.random((2, 48))
    history = rng.uniform(-0.4, 0.4, (48, 2, 2, 16, 2, 2))
    history[4, 1, 1, 5] = 0
    data = {
        "p": p,
        "history": history,
        "prompt": displays(new_strings),
        "anchor": displays(old_strings),
        "index": index,
        "lexical": lexical,
    }
    logits = rng.normal(size=(96, 6, 2, 2, 2, 16, 2))
    logits[:, 5] = logits[:, 0]
    logits[:, 4] = logits[:, 0, :, ..., ::-1]
    off = rng.normal(size=(96, 2))
    derivative = rng.normal(size=(96, 3))
    keys = p[1, index]
    r = (weight * keys.repeat(2, axis=0)[..., None]).sum(1)
    margin = np.empty((11, 48, 2, 2, 16))

    def balance(a):
        return (a[::2] - a[1::2]) / 2

    diff = logits[..., 0] - logits[..., 1]
    margin[:6] = np.moveaxis(balance((diff[:, :, 0] - diff[:, :, 1]) / 2), 1, 0)
    margin[6] = balance(off[:, 0] - off[:, 1])[:, None, None, None]
    x, y = np.moveaxis(history.sum(-1), -1, 0)
    value = np.zeros((96, 2, 2, 16))
    for i in range(96):
        for h in range(3):
            value[i] += derivative[i, h] * (
                r[i, h] * x[i // 2] - (1 - r[i, h]) * y[i // 2]
            )
    margin[7] = balance(value)
    avg = (r[::2] + r[1::2]).mean(-1) / 2
    for arm, s in enumerate((avg, np.full(48, 0.5), (lexical * keys).sum(1)), 8):
        ratio = s[:, None, None, None]
        margin[arm] = ratio * x - (1 - ratio) * y
    run = {
        "query": query,
        "oldQuery": old,
        "weight": weight,
        "r": r,
        "derivative": derivative,
        "logits": logits,
        "off": off,
        "margin": margin,
        "live": np.zeros((4, 3, 2)),
    }
    edge = rng.uniform(-1, 1, size=(48, 2, 16))
    path = 0.61375 + 0.21375 * edge[None, :, None] * np.sign(margin)
    return data, run, 1, edge, path


class TestKeyMatchAudit(unittest.TestCase):
    def test_independent_rebuild(self):
        result = audit.verify(*fixture())
        self.assertTrue(result["passed"])
        self.assertEqual(result["changed"], 48 * 2 * 2 * 16)
        for key in (
            "weightError",
            "rError",
            "marginError",
            "lexicalError",
            "pathError",
        ):
            self.assertLess(np.max(result[key]), 1e-12)

    def test_affinity_invariance_and_degenerate_keys(self):
        data, run, *_ = fixture()
        v = np.linspace(-2, 2, 42).reshape(2, 3, 7)
        shift = np.tile(v, (48, 1, 1))
        weight = audit.affinities(
            shift + 2 * run["query"], shift + 2 * run["oldQuery"], data["index"]
        )
        np.testing.assert_allclose(weight, run["weight"], atol=1e-12, rtol=0)
        with self.assertRaises(ValueError):
            audit.affinities(
                run["query"], np.zeros_like(run["oldQuery"]), data["index"]
            )
        data["index"][0, 0] = data["index"][0, 1]
        with self.assertRaises(ValueError):
            audit.affinities(run["query"], run["oldQuery"], data["index"])

    def test_reject_corrupted_inputs_and_scores(self):
        data, run, j, edge, path = fixture()
        for arr in (
            run["r"],
            run["weight"],
            data["lexical"],
            run["derivative"],
            run["live"],
            path,
        ):
            with self.subTest(shape=arr.shape):
                before = arr.flat[0]
                arr.flat[0] += 0.01
                with self.assertRaises((AssertionError, ValueError)):
                    audit.verify(data, run, j, edge, path)
                arr.flat[0] = before
        for arm in range(11):
            with self.subTest(arm=arm):
                run["margin"][arm, 3, 0, 0, 0] += 0.1
                with self.assertRaises(ValueError):
                    audit.verify(data, run, j, edge, path)
                run["margin"][arm, 3, 0, 0, 0] -= 0.1

    def test_exact_restoration_and_ties(self):
        data, run, j, edge, path = fixture()
        near = run["margin"][10, 4, 1, 1, 5]
        self.assertEqual(near, 0.0)
        run["margin"][10, 4, 1, 1, 5] = 1e-12
        self.assertTrue(audit.verify(data, run, j, edge, path)["restored"])
        # A constant logit shift leaves the paired margin invariant.
        run["logits"][2, 5, 1, 1, 0, 1] += 0.2
        with self.assertRaises(AssertionError):
            audit.verify(data, run, j, edge, path)
