"""R7845. Synthetic paired histories with one, two or no identifying observations."""

import unittest
from functools import lru_cache

import numpy as np
import rtm_repair_memocalc_feature as arithmetic
import rtm_repair_memopick_verify as v


@lru_cache(maxsize=1)
def _inputs():
    panel = [
        [((7, 7), 7, 7), ((10, 3), 10, 3), ((8, 8), 8, 8), ((12, 4), 12, 4)],
        [((9, 9, 4), 9, 9), ((5, 5, 8), 5, 5), ((4, 7, 2), 4, 7), ((5, 9, 3), 5, 9)],
        [((6, 2), 8, 12), ((3, 5), 8, 15), ((5, 2), 7, 10), ((7, 3), 10, 21)],
        [
            ((7, 4, 3), 25, 19),
            ((8, 2, 1), 15, 10),
            ((4, 3, 3), 9, 13),
            ((6, 3, 4), 14, 18),
        ],
    ]
    rows = np.asarray([[list(map(repr, t)) for t in group] for group in panel])
    key = np.empty((4, 2, 2, 2, 2, 3, 19))
    counts = np.empty((4, 2, 2, 2, 2, 3, 3, 2), dtype=np.int64)
    for i, j, h, b, swap in np.ndindex(4, 2, 2, 2, 2):
        history = (rows[i, 0, 0], rows[i, 0, 1 + h])
        probe = (rows[i, j + 1, 0], rows[i, j + 1, 1 + b])
        for k, records in enumerate(([history], [probe], [history, probe])):
            _, key[i, j, h, b, swap, k], counts[i, j, h, b, swap, k] = (
                arithmetic.materialize(records, rows[i, 3], swap)
            )
    rng = np.random.default_rng(7845)
    train = rng.normal(size=(1024, 3, 19))
    train[1::2] = -train[::2]
    mass = np.zeros((64, 2, 2, 2, 2, 2))
    for truth, old_error, probe_error, display in np.ndindex(2, 2, 2, 2):
        w = 0.5 * (0.25 if old_error else 0.75) * (0.10 if probe_error else 0.90)
        mass[:, :, truth ^ old_error, truth ^ probe_error, display, truth ^ display] = w
    d = {
        "runs": np.concatenate([rows] * 16),
        "testKey": np.concatenate([key] * 16),
        "support": np.concatenate([counts] * 16),
        "trainKey": train,
        "trainMass": mass.reshape(1024, 2),
        "coef": rng.normal(size=10),
    }
    logits = [
        {"logits": rng.normal(size=(64, 2, 2, 2, 2, 8, 2)).astype(np.float32)}
        for _ in range(2)
    ]
    return d, logits


def _predictions(d, raw):
    x = d["trainKey"].reshape(1024, 57)
    mass = d["trainMass"]
    w = mass.sum(-1) * 4
    y = (mass[:, 0] - mass[:, 1]) / mass.sum(-1)
    beta = np.linalg.solve(x.T @ (w[:, None] * x) + np.eye(57), x.T @ (w * y))
    margins = np.empty((2, 64, 2, 2, 2, 11))
    for i, r in enumerate(raw):
        g = r["logits"].astype(float) @ np.array([1.0, -1.0])
        margins[i, ..., :8] = (g[..., 0, :] - g[..., 1, :]) / 2
    for i, j, h, b in np.ndindex(64, 2, 2, 2):
        keys = d["testKey"][i, j, h, b, 0]
        margins[:, i, j, h, b, 8] = keys.ravel() @ beta
        for which in [1, 2]:
            for left, right in d["support"][i, j, h, b, 0, which]:
                if left + right:
                    result = (left - right) / (left + right)
                    break
            else:
                result = keys[which, :10] @ d["coef"]
            margins[:, i, j, h, b, 8 + which] = result
    return {
        "margins": margins,
        "vote": (
            (margins > 1e-12).astype(np.int8) - (margins < -1e-12).astype(np.int8)
        ),
    }


def _oracle(votes):
    out = np.zeros((2, 64, 2, 11))
    for condition, (drift, q) in enumerate(((0.0, 1.0), (0.25, 0.9))):
        for actual, i, old_error, probe_error in np.ndindex(2, 2, 2, 2):
            mass = (
                0.25
                * (drift if old_error else 1 - drift)
                * (1 - q if probe_error else q)
            )
            v = votes[:, :, i, actual ^ old_error, actual ^ probe_error]
            out[:, :, condition] += mass * ((v == 1 - 2 * actual) + 0.5 * (v == 0))
    overall = out.mean(1)
    return {
        "groups": np.stack(
            [out[:, i : i + 4].mean(1) for i in range(0, 64, 4)], axis=1
        ),
        "overall": overall,
        "ambiguous": out[:, np.arange(64) % 4 < 2].mean(1),
        "summary": overall.mean(1),
    }


class PickVerification(unittest.TestCase):
    def test_weighted_replay(self):
        d, raw = _inputs()
        z = _predictions(d, raw)
        y = _oracle(z["vote"])
        result = v.verify(d, raw, z, y)
        for k in y:
            np.testing.assert_allclose(result[k], y[k], atol=1e-14, rtol=0)

    def test_clean_and_noisy_anchors(self):
        votes = np.zeros((2, 64, 2, 2, 2, 11), dtype=np.int8)
        votes[..., 0] = np.array([1, -1])[:, None]
        votes[..., 1] = np.array([1, -1])
        votes[:, :, :, 0, 1, 2] = 1
        votes[:, ::4, :, :, :, 3] = votes[:, ::4, :, :, :, 0]
        y = v.recount(votes)
        np.testing.assert_allclose(y["overall"][0, :, :2], [[1.0, 1.0], [0.75, 0.9]])
        np.testing.assert_array_equal(y["overall"][:, :, 4:], 0.5)
        np.testing.assert_allclose(y["ambiguous"][1, :, 3], [0.75, 0.625])
        np.testing.assert_allclose(
            y["overall"], _oracle(votes)["overall"], atol=1e-14, rtol=0
        )

    def test_corrupted_observations(self):
        d, _ = _inputs()
        for k in ["testKey", "support"]:
            a = d[k].copy()
            a[5, 1, 0, 1, 1, 2, 0] += 1
            with self.subTest(k=k), self.assertRaises(AssertionError):
                v._evidence({**d, k: a})
        m = d["trainMass"].copy()
        m[5] = m[5, ::-1]
        with self.assertRaises(AssertionError):
            v._ridge({**d, "trainMass": m})

    def test_changed_decisions_and_ambiguous_groups(self):
        d, raw = _inputs()
        z = _predictions(d, raw)
        y = _oracle(z["vote"])
        wrong = z["vote"].copy()
        wrong[0, 1, 1, 1, 1, 0] *= -1
        with self.assertRaises(AssertionError):
            v.verify(d, raw, dict(z, vote=wrong), y)
        with self.assertRaises(AssertionError):
            v.verify(d, raw, z, dict(y, ambiguous=y["ambiguous"] + 0.01))
