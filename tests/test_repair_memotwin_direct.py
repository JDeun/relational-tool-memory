import unittest

import numpy as np
from rtm_repair_memotwin_direct import scores


def _fixture():
    rng = np.random.default_rng(8332)
    x = {
        split + name: rng.normal(size=(128, 8, 5)).astype(np.float32)
        for name in ("Mean", "Query")
        for split in ("train", "test")
    }
    texts = ["응답" + "a" * (i % 8 + 1) + "ab" for i in range(256)]
    texts[128:131] = ["없는말", "🙂응답aaaaab?", "a"]
    return x, {"conditions": np.array(texts)}, np.arange(128) % 8


def _primal(features, targets):
    train = features[: len(targets)]
    gram = train.T @ train + np.eye(train.shape[1]) * 0.1
    return features[len(train) :] @ np.linalg.solve(gram, train.T @ targets)


def _normalize(a):
    norm = np.sqrt((a * a).sum(1))[:, None]
    return a / np.where(norm == 0, 1, norm)


class TwinDirectTests(unittest.TestCase):
    def test_independent_primal_and_training_vocabulary(self):
        x, v, labels = _fixture()
        x["trainMean"][0, 0] = 0
        x["testQuery"][:, 5] += 10
        out = scores(x, v, labels)
        self.assertEqual(set(out), {"mean", "query", "joint", "char"})
        for arr in out.values():
            self.assertEqual(arr.shape, (128, 8, 8))
            self.assertEqual(arr.dtype, np.float64)
        y = np.eye(8)[labels]
        views = {}
        for key in ("mean", "query"):
            rows = np.vstack([x[part + key.title()] for part in ("train", "test")])
            unit = _normalize(rows.reshape(2048, -1).astype(float))
            views[key] = _normalize(unit - np.average(unit[:1024], axis=0))
        views["joint"] = np.hstack(list(views.values())) / np.sqrt(2)
        for key, features in views.items():
            expected = _primal(features, y.repeat(8, axis=0))
            np.testing.assert_allclose(
                out[key].reshape(-1, 8), expected, atol=1e-10, rtol=0
            )

        # Explicit dense counts include overlapping occurrences in each string.
        grams = [
            [
                s[i:j]
                for i in range(len(s))
                for j in range(i + 2, min(len(s), i + 4) + 1)
            ]
            for s in v["conditions"]
        ]
        vocabulary = sorted(set().union(*grams[:128]))
        dense = np.array([[row.count(g) for g in vocabulary] for row in grams])
        char = _primal(_normalize(dense), y)
        np.testing.assert_allclose(
            out["char"], np.repeat(char[:, None], 8, axis=1), atol=1e-10, rtol=0
        )
        np.testing.assert_array_equal(out["char"][[0, 2]], 0)

    def test_isolation_and_zero_views(self):
        x, v, labels = _fixture()
        x["trainQuery"].fill(0)
        x["testQuery"].fill(0)
        first = scores(x, v, labels)
        np.testing.assert_array_equal(first["query"], 0)
        x["testMean"][0] *= -1
        v["conditions"][128] = "aaaaab"
        second = scores(x, v, labels)
        for key in first:
            np.testing.assert_allclose(
                first[key][1:], second[key][1:], atol=1e-12, rtol=0
            )
        self.assertFalse(np.allclose(first["mean"][0], second["mean"][0]))
        self.assertFalse(np.allclose(first["char"][0], second["char"][0]))

    def test_malformed_inputs(self):
        x, v, labels = _fixture()
        with self.assertRaises(ValueError):
            scores(x, v, labels // 2)
        x["trainMean"][0, 1, 2] = np.nan
        with self.assertRaises(ValueError):
            scores(x, v, labels)
