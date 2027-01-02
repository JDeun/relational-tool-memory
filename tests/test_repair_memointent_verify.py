"""R7791. Synthetic intent selection, display symmetry and leakage checks."""

import unittest

import numpy as np
import rtm_repair_memointent_verify as v


def _inputs():
    rng = np.random.default_rng(7791)
    texts = np.tile(
        np.array(
            [
                ["AAA bb", "b aaa", "AaA\t  BB", "b aaa!"],
                ["문을 닫아", "창을 열어", "문을\n 닫아 주세요", "창을 열어 줘"],
            ]
        ),
        (64, 1, 1),
    )
    raw = []
    for width in (5, 9):
        r = {
            key: rng.standard_normal((64, 2, 4, width)).astype(np.float32)
            for key in ("mid", "final")
        }
        r["logits"] = rng.standard_normal((64, 2, 2, 2, 3, 2)).astype(np.float32)
        raw.append(r)
    return {"texts": texts}, raw


def _sign(x):
    return int(x > 1e-12) - int(x < -1e-12)


def _distance(a, b, q):
    def cosine(x):
        scale = np.linalg.norm(x) * np.linalg.norm(q)
        return x @ q / scale if scale else 0.0

    return _sign(cosine(a) - cosine(b))


def _grams(words):
    pairs = []
    for w in words:
        s = " ".join(w.lower().split())
        pairs.append([s[j : j + 2] for j in range(len(s) - 1)])
    vocab = sorted(set().union(*pairs))
    return np.array([[row.count(t) for t in vocab] for row in pairs], float)


def _oracle(d, raw):
    out = np.zeros((2, 64, 2, 2, 11), np.int8)
    score = np.zeros_like(out, float)
    for m, i, l, q in np.ndindex(2, 64, 2, 2):
        x = out[m, i, l, q]
        r = raw[m]
        logits = r["logits"][i, l, q].astype(float)
        a = logits[0, :, 0] - logits[0, :, 1]
        b = logits[1, :, 1] - logits[1, :, 0]
        x[:3] = [_sign(t) for t in (a + b) / 2]
        x[9] = _sign((a[0] + b[0] - a[2] - b[2]) / 4)
        for k, key in ((3, "mid"), (5, "final")):
            triple = r[key][i, l, [0, 1, q + 2]].astype(float)
            x[k] = _distance(*triple)
            x[k + 1] = _distance(*(triple - (triple[0] + triple[1]) / 2))
        x[7] = _distance(*_grams(d["texts"][i, l, [0, 1, q + 2]]))
        x[8] = _sign(x[1] + x[4] + x[6] + x[7])
        score[m, i, l, q] = (x == (1 - 2 * q)) + 0.5 * (x == 0)
    return {"vote": out}, {
        "overall": score.mean((1, 2, 3)),
        "groups": np.stack(
            [score[:, i : i + 4].mean((1, 2, 3)) for i in range(0, 64, 4)], axis=1
        ),
        "language": score.mean((1, 3)),
        "domain": np.stack(
            [score[:, :32].mean((1, 2, 3)), score[:, 32:].mean((1, 2, 3))], axis=1
        ),
    }


class TestIntentVerify(unittest.TestCase):
    def test_independent_request_oracle(self):
        d, raw = _inputs()
        z, y = _oracle(d, raw)
        result = v.verify(d, raw, z, y)
        self.assertEqual(result.keys(), z.keys() | y.keys())
        for key in y:
            np.testing.assert_array_equal(result[key], y[key])
        np.testing.assert_array_equal(result["vote"], z["vote"])

    def test_current_request_only_and_display_symmetry(self):
        d, raw = _inputs()
        vote = v.decisions(d, raw)
        for r in raw:
            r["logits"] = r["logits"][:, :, :, ::-1, :, ::-1]
        np.testing.assert_array_equal(v.decisions(d, raw), vote)
        d["texts"][:, :, 3] = "새 질문"
        for r in raw:
            for name in ("mid", "final"):
                r[name][:, :, 3] = -300.0
            r["logits"][:, :, 1] = 0.0
        np.testing.assert_array_equal(v.decisions(d, raw)[:, :, :, 0], vote[:, :, :, 0])

    def test_half_contrasts_centering_and_zero_vectors(self):
        d, raw = _inputs()
        d["texts"][:] = "x"
        for r in raw:
            r["logits"] = np.zeros((64, 2, 2, 2, 3, 2))
            r["logits"][:, :, :, 0, :, 0] = [10e-12, 2e-12, 5e-12]
            r["mid"][:] = 0
            r["final"][:] = 0
            r["mid"][:, :, :, 0] = [3, 1, 2, 1]
        votes = v.decisions(d, raw)
        np.testing.assert_array_equal(
            votes[0, 0, 0, 0], [1, 0, 1, 0, 0, 0, 0, 0, 0, 1, 0]
        )
        np.testing.assert_array_equal(
            votes[0, 0, 0, 1], [1, 0, 1, 0, -1, 0, 0, 0, -1, 1, 0]
        )
        for r in raw:
            r["logits"][:, :, :, 0, 0, 0] = 8e-12
        np.testing.assert_array_equal(v.decisions(d, raw)[..., 9], 0)

    def test_bigram_multiplicities_and_unicode(self):
        self.assertEqual(
            v._grams("  AaaA   a\t"), {("a", "a"): 3, ("a", " "): 1, (" ", "a"): 1}
        )
        self.assertEqual(
            v._grams("창\n열어"), {("창", " "): 1, (" ", "열"): 1, ("열", "어"): 1}
        )
        self.assertEqual(v._grams("가"), {})
        self.assertAlmostEqual(
            v._similarity(v._grams("aaab"), v._grams("aab")), 3 / np.sqrt(10)
        )

    def test_invalid_trace_or_changed_score(self):
        d, raw = _inputs()
        z, y = _oracle(d, raw)
        with self.assertRaises(AssertionError):
            v.verify(d, raw, z, dict(y, language=y["language"] + 0.001))
        z["vote"][1, 42, 0, 0, 10] = 1
        with self.assertRaises(AssertionError):
            v.verify(d, raw, z, y)
        raw[0]["mid"][0, 0, 0, 0] = np.nan
        with self.assertRaises(ValueError):
            v.decisions(d, raw)
