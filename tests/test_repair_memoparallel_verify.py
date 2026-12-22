"""Synthetic controls for the R7923 rotating reliability replay."""

import unittest
from functools import lru_cache
from math import comb

import numpy as np
import rtm_repair_memoparallel_verify as verifier
import test_repair_memorevise_verify as prior

RATES = np.array([[0.25, 0.10], [0.10, 0.25], [0.45, 0.05], [0.05, 0.45], [0.20, 0.20]])
PROFILES = np.array([[0.35, 0.1], [0.2, 0.2], [0.1, 0.35]])


def _mix():
    def law(p):
        return [comb(12, k) * p**k * (1 - p) ** (12 - k) for k in range(13)]

    a, b = np.indices((13, 13))
    out = []
    for e, f in RATES:
        joint = np.outer(law(e), law(f))
        out.append(
            [joint[mask].sum() for mask in (a - b >= 2, abs(a - b) < 2, b - a >= 2)]
        )
    return np.array(out)


def _training(d):
    profiles = np.array([[0.25, 0.1], [0.1, 0.25], [0.1, 0.1], [0.25, 0.25]])
    index, _, h, b, display = np.indices((64, 2, 2, 2, 2)).reshape(5, -1)
    trust = profiles[(index + np.arange(4)[:, None]) % 4]
    e, f = np.moveaxis(trust, -1, 0)
    mass = np.stack(
        [
            0.5
            * np.where(h == t ^ display, 1 - e, e)
            * np.where(b == t ^ display, 1 - f, f)
            for t in range(2)
        ],
        axis=-1,
    )
    train = np.tile(d["trainKey"].reshape(1024, 57), (4, 1))
    design = np.column_stack(
        (train, train * (1 - 2 * e.reshape(-1, 1)), train * (1 - 2 * f.reshape(-1, 1)))
    )
    weights = 4 * mass.reshape(-1, 2)
    coef = np.linalg.solve(
        design.T @ (weights.sum(1)[:, None] * design) + np.eye(171),
        design.T @ (weights[:, 0] - weights[:, 1]),
    )
    x = d["testKey"][..., 0, :, :].reshape(64, 2, 2, 2, 57)
    ridge = np.stack(
        [
            np.concatenate((x, x * (1 - 2 * u), x * (1 - 2 * v)), axis=-1) @ coef
            for u, v in PROFILES
        ]
    )
    return trust, mass, coef, ridge


def _scores(v, mix):
    scores = np.zeros((2, 64, 5, 10))
    for i, (e, f) in enumerate(RATES):
        for j, t, h, b in np.ndindex(2, 2, 2, 2):
            p = 0.25 * (e if h != t else 1 - e) * (f if b != t else 1 - f)
            vote = v[:, :, :, j, h, b]
            credit = (vote == 1 - 2 * t) + 0.5 * (vote == 0)
            for profile, prob in enumerate(mix[i]):
                scores[:, :, i, :9] += p * prob * credit[:, profile]
            scores[:, :, i, 9] += p * credit[:, 1, :, 0]
    return scores.reshape(2, 16, 4, 5, 10).mean(2)


@lru_cache(maxsize=1)
def _example():
    base, _ = prior._inputs()
    trust, mass, coef, ridge = _training(base)
    clean = np.stack((base["testKey"][:, :, 0, 0], base["testKey"][:, :, 1, 1]), axis=2)
    d = {
        **base,
        "trainTrust": trust,
        "trainMass": mass,
        "profiles": PROFILES,
        "repairedKey": clean.reshape(512, 3, 19),
        "repairedCheckKey": clean.reshape(512, 3, 19),
    }
    rng = np.random.default_rng(7923)
    raw = []
    margins = np.empty((2, 3, 64, 2, 2, 2, 9))
    margins[..., 8] = ridge
    for i in range(2):
        logits = rng.normal(size=(3, 64, 2, 2, 2, 2, 8, 2)).astype(np.float32)
        live = logits[..., 0, :]
        restored = live.reshape(3, 64, 2, 4, 2, 2)[:, :, :, [0, 3]].reshape(3, 512, 2)
        control = np.zeros((3, 2, 120, 4))
        control[..., 1] = np.array([0.001, 0.019])[:, None]
        control[2, 1, : 6 + i, 3] = 1
        raw.append(
            {
                "logits": logits,
                "live": live.copy(),
                "restored": restored.copy(),
                "restoredCheck": restored.copy(),
                "control": control,
            }
        )
        gap = logits.astype(float) @ np.array([1.0, -1.0])
        margins[i, ..., :8] = (gap[..., 0, :] - gap[..., 1, :]) / 2
    vote = np.where(abs(margins) <= 1e-12, 0, np.sign(margins)).astype(np.int8)
    mix = _mix()
    z = {"margins": margins, "vote": vote, "coef": coef, "mix": mix, "rates": RATES}
    groups = _scores(vote, mix)
    changed = np.zeros((2, 3, 2))
    changed[:, 2, 1] = [6 / 120, 7 / 120]
    y = {
        "groups": groups,
        "summary": groups.mean((1, 2)),
        "changed": changed,
        "kl": np.tile([0.001, 0.019], (2, 3, 1)),
        "preserved": np.array([True, False]),
    }
    return d, raw, z, y


class TestParallel(unittest.TestCase):
    def test_full_replay(self):
        d, raw, z, y = _example()
        result = verifier.verify(d, raw, z, y)
        for k in y:
            np.testing.assert_allclose(result[k], y[k], atol=1e-12, rtol=0)

    def test_audited_vs_neutral(self):
        v = np.zeros((2, 3, 64, 2, 2, 2, 9), np.int8)
        v[:, 0, ..., 0] = 1 - 2 * np.arange(2)
        v[:, 2, ..., 0] = 1 - 2 * np.arange(2)[:, None]
        mix = _mix()
        y = verifier._scores(v, mix)
        np.testing.assert_allclose(y["groups"][..., 9], 0.5)
        expected = (
            (1 - RATES[:, 1]) * mix[:, 0]
            + 0.5 * mix[:, 1]
            + (1 - RATES[:, 0]) * mix[:, 2]
        )
        np.testing.assert_allclose(y["groups"][0, 0, :, 0], expected)
        np.testing.assert_allclose(mix[[1, 3], ::-1], mix[[0, 2]])

    def test_corruption(self):
        d, raw, z, y = _example()
        with self.assertRaisesRegex(AssertionError, "trainTrust"):
            verifier.verify({**d, "trainTrust": d["trainTrust"][::-1]}, raw, z, y)
        with self.assertRaisesRegex(AssertionError, "trainMass"):
            verifier.verify({**d, "trainMass": d["trainMass"][..., ::-1]}, raw, z, y)
        with self.assertRaisesRegex(AssertionError, "mix"):
            verifier.verify(d, raw, {**z, "mix": z["mix"][:, ::-1]}, y)
        with self.assertRaisesRegex(AssertionError, "preserved"):
            verifier.verify(d, raw, z, {**y, "preserved": np.ones(2, bool)})

    def test_repair_and_general(self):
        _, raw, _, _ = _example()
        for k in ("live", "restored", "restoredCheck"):
            blank = {name: np.zeros_like(value) for name, value in raw[0].items()}
            blank[k][2].flat[0] = 0.001
            with self.subTest(k=k), self.assertRaisesRegex(AssertionError, k):
                verifier._trace(blank)
        control = raw[0]["control"].copy()
        control[0, 0, 0, 0] = 1e-12
        out = verifier._general([{**raw[0], "control": control}, raw[1]])
        self.assertFalse(out["preserved"].any())
