"""R7827. Synthetic expression counts, model logits and grouped outcomes."""

import unittest
from functools import lru_cache

import numpy as np
import rtm_repair_memocalc_feature as features
import rtm_repair_memocalc_verify as v


@lru_cache(maxsize=1)
def _inputs():
    rng = np.random.default_rng(7827)
    panel = [
        [((7, 7), 7, 7), ((10, 3), 10, 3), ((12, 4), 12, 4)],
        [((6, 2), 8, 12), ((3, 5), 8, 15), ((7, 3), 10, 21)],
        [((5, 3, 2), 13, 21), ((1, 4, 9), -5, 40), ((7, 3, 11), 10, 36)],
        [((12, 5), 2, 3), ((10, 4), 2, 3), ((21, 8), 5, 3)],
    ]
    runs = np.asarray([[list(map(repr, row)) for row in case] for case in panel] * 16)
    train = rng.normal(size=(480, 19))
    target = np.tile([0, 1, 1, 0], 120)
    d = dict(
        runs=runs,
        trainKey=train,
        trainTarget=target,
        coef=rng.normal(size=10),
        **features.test(runs),
    )
    raw = []
    for _ in range(2):
        logits = rng.normal(size=(64, 2, 4, 2, 6, 2)).astype(np.float32)
        logits[::4, 1, 0] = logits[::4, 0, 0]
        logits[:, 0, 1, :, 0] = 0
        raw.append({"logits": logits})
    return d, raw


def _expected(d, raw):
    x = d["trainKey"]
    w = np.linalg.solve(x.T @ x + np.eye(19), x.T @ (1 - 2 * d["trainTarget"]))
    margins = np.empty((2, 64, 2, 4, 9))
    for i, r in enumerate(raw):
        gaps = r["logits"].astype(float) @ np.array([1.0, -1.0])
        margins[i, ..., :6] = (gaps[..., 0, :] - gaps[..., 1, :]) / 2
    for j, k, t in np.ndindex(64, 2, 4):
        key = d["testKey"][j, k, t, 0]
        old = key[:10] @ d["coef"]
        simple = old
        for a, b in d["support"][j, k, t, 0]:
            if a + b:
                simple = (a - b) / (a + b)
                break
        margins[:, j, k, t, 6:] = old, key @ w, simple
    vote = (margins > 1e-12).astype(np.int8) - (margins < -1e-12).astype(np.int8)
    target = np.array([1, -1])[:, None, None]
    points = (vote == target) + 0.5 * (vote == 0)

    def group(m):
        return np.stack([m[:, i : i + 4].mean((1, 2)) for i in range(0, 64, 4)], 1)

    return {"margins": margins, "vote": vote}, {
        "groups": group(points),
        "ties": group(vote == 0),
        "overall": points.mean((1, 2)),
        "ambiguous": points[:, ::4].mean((1, 2)),
    }


class TestArithmeticVerify(unittest.TestCase):
    def test_expression_identity_and_undefined_division(self):
        simple, pair, nested = v._bank((0, 2, 5))
        self.assertEqual((len(simple), len(pair), len(nested)), (13, 54, 486))
        self.assertEqual(pair.count(None), 6)
        self.assertEqual(nested.count(None), 108)
        self.assertEqual(v._ops(-5, 3)[4:7], (-2, -1, 1))
        self.assertEqual(v._ops(5, -3)[4:7], (-2, -1, -1))
        rows = np.array(
            [["(7, 7)", "7", "7"], ["(10, 3)", "10", "3"], ["(12, 4)", "12", "4"]]
        )
        counts = v._support(rows)
        np.testing.assert_array_equal(counts[0, 0, 0, 0], [2, 2])
        np.testing.assert_array_equal(counts[0, 2, 0, 0], [2, 0])
        np.testing.assert_array_equal(counts[1, 2, 0, 0], [0, 2])
        np.testing.assert_array_equal(counts[:, :, 1], counts[:, :, 0, :, ::-1])

    def test_independent_replay(self):
        d, raw = _inputs()
        z, y = _expected(d, raw)
        result = v.verify(d, raw, z, y)
        np.testing.assert_array_equal(result["ambiguous"][:, 0], 0.5)
        np.testing.assert_array_equal(result["ties"][:, :, 1, 0], 0.5)
        np.testing.assert_array_equal(z["vote"][:, ::4, :, 0, 8], 0)
        for k in y:
            np.testing.assert_array_equal(result[k], y[k])

    def test_tampered_evidence(self):
        d, raw = _inputs()
        z, y = _expected(d, raw)
        for name, loc in (
            ("support", (1, 0, 2, 0, 1, 0)),
            ("testKey", (2, 1, 0, 1, 0)),
            ("testKey", (3, 1, 1, 0, 12)),
        ):
            a = d[name].copy()
            a[loc] += 1
            with self.subTest(name=name, loc=loc), self.assertRaises(AssertionError):
                v.verify({**d, name: a}, raw, z, y)

    def test_tampered_votes_and_metrics(self):
        d, raw = _inputs()
        z, y = _expected(d, raw)
        with self.assertRaises(AssertionError):
            v.verify(d, raw, dict(z, vote=-z["vote"]), y)
        with self.assertRaises(AssertionError):
            v.verify(d, raw, z, dict(y, ties=y["ties"] + 0.01))
        altered = [{"logits": raw[0]["logits"].copy()}, raw[1]]
        altered[0]["logits"][0, :, 0, 0, 0, 0] = [99, -99]
        z, y = _expected(d, altered)
        with self.assertRaises(AssertionError):
            v.verify(d, altered, z, y)
