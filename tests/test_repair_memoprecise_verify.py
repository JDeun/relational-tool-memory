"""Independent float-valued synthetic controls for R7887."""

import unittest
from ast import literal_eval
from functools import lru_cache

import numpy as np
import rtm_repair_memoprecise_verify as verifier
import test_repair_memorevise_verify as prior


def _oracle(pair, q, a, b):
    maps = []
    groups = []
    candidates = np.array([[a], [b]])
    s = np.sign(a - b)
    for x, y in pair:
        q = np.asarray(q)
        x = np.asarray(x)
        g = (
            np.arcsinh(
                np.r_[y, a, b, np.pad(x, (0, 5 - len(x))), np.pad(q, (0, 5 - len(q)))]
            )
            / 8
        )
        maps.append(np.r_[s, s * g[0], s * g[1:3].mean(), g[1] - g[2], s * g[3:]])
        d = q - x
        ratio = q / x
        i, j = np.triu_indices(len(x), 1)
        preds = (
            [y],
            np.r_[y + d, y - d],
            y * ratio,
            np.r_[y + d[i] + d[j], y + d[i] - d[j], y - d[i] + d[j], y - d[i] - d[j]],
            y * (ratio[i] * ratio[j]),
            np.r_[y * ratio[i] / ratio[j], y * ratio[j] / ratio[i]],
        )
        groups.append(
            [abs(p - candidates) / (1 + abs(candidates) + np.abs(p)) for p in preds]
        )
    out = list(np.mean(maps, axis=0))
    for rows in zip(*groups, strict=True):
        e = np.mean(rows, axis=0)
        low = e.min(axis=1)
        out.extend(
            (
                low[1] - low[0],
                np.exp(-16 * low) @ [1, -1],
                np.exp(-256 * low) @ [1, -1],
                np.exp(-16 * e).mean(1) @ [1, -1],
            )
        )
    return np.array(out)


def _ridge(key, mass):
    x = key.reshape(1024, -1)
    weights = mass.sum(1) * 4
    return np.linalg.solve(
        x.T @ (weights[:, None] * x) + np.eye(x.shape[1]),
        x.T @ (4 * (mass[:, 0] - mass[:, 1])),
    )


@lru_cache(maxsize=1)
def _inputs():
    base, raw = prior._inputs()
    d = dict(base)
    extra = np.empty((4, 2, 2, 2, 2, 3, 38))
    for i, j, h, b, k in np.ndindex(4, 2, 2, 2, 2):
        r = d["runs"][i]
        pair = [
            (literal_eval(r[j, 0]), int(r[j, 1 + h])),
            (literal_eval(r[1 - j, 0]), int(r[1 - j, 1 + b])),
        ]
        for s, obs in enumerate([pair[:1], pair[1:], pair]):
            extra[i, j, h, b, k, s] = _oracle(
                obs, literal_eval(r[2, 0]), int(r[2, 1 + k]), int(r[2, 2 - k])
            )
    key = np.concatenate((base["testKey"], np.tile(extra, (16, 1, 1, 1, 1, 1, 1))), -1)
    d["testKey"] = key
    d["trainRuns"] = d["runs"][::-1]
    d["trainKey"] = key[::-1].reshape(1024, 3, 57)
    rng = np.random.default_rng(7887)
    raw = [
        {
            **r,
            "logits": np.concatenate(
                (r["logits"], rng.normal(size=(64, 2, 2, 2, 2, 1, 2))), -2
            ),
        }
        for r in raw
    ]
    old = prior._oracle({**base, "trainKey": d["trainKey"][..., :19]}, raw)
    coef = _ridge(d["trainKey"], d["trainMass"])
    proj = key[..., 0, :, :].reshape(64, 2, 2, 2, 171) @ coef
    m = old["margins"]
    margins = np.concatenate(
        (m[..., :13], np.broadcast_to(proj, m.shape[:-1])[..., None], m[..., 13:]),
        axis=-1,
    )
    vote = np.where(abs(margins) <= 1e-12, 0, np.sign(margins)).astype(np.int8)
    z = {"margins": margins, "vote": vote, "coef": coef, "oldCoef": old["coef"]}
    # The previous test enumerates 15 paths. Project each overlapping
    # window independently to check all 17 without changing that oracle.
    y = prior._scores(vote[..., :15], d["runs"])
    tail = prior._scores(vote[..., 2:], d["runs"])
    for k in y:
        axis = -2 if k == "corrections" else -1
        y[k] = np.concatenate((y[k], np.take(tail[k], [-2, -1], axis=axis)), axis=axis)
    return d, raw, z, y


class TestMemoprecise(unittest.TestCase):
    def test_replay(self):
        d, raw, z, y = _inputs()
        metrics = verifier.verify(d, raw, z, y)
        for key in y:
            np.testing.assert_allclose(metrics[key], y[key], rtol=0, atol=1e-14)

    def test_prediction_alignment(self):
        pair = [((3, 7, 2, 3, 5), -4), ((7, 3, 2, 6, 2), 5)]
        q = (5, 4, 5, 4, 3)
        parts = [verifier._record(x, y, q, 4, 2) for x, y in pair]
        actual = verifier._extension(*parts)
        np.testing.assert_allclose(actual, _oracle(pair, q, 4, 2), atol=1e-12, rtol=0)
        average = np.mean([verifier._extension(r) for r in parts], axis=0)
        np.testing.assert_allclose(average[:14], actual[:14])
        self.assertGreater(abs(actual[14:] - average[14:]).max(), 0.01)
        swapped = [verifier._record(x, y, q, 2, 4) for x, y in pair]
        np.testing.assert_allclose(
            verifier._extension(*swapped), -actual, rtol=0, atol=1e-12
        )

    def test_corruption(self):
        d, raw, z, y = _inputs()
        for k in ("trainKey", "testKey"):
            altered = d[k].copy()
            altered[..., 2, -1] += 0.01
            with self.subTest(key=k), self.assertRaisesRegex(AssertionError, k):
                verifier.verify({**d, k: altered}, raw, z, y)
        with self.assertRaisesRegex(AssertionError, "oldCoef"):
            verifier.verify(d, raw, {**z, "oldCoef": z["oldCoef"] + 0.1}, y)
        with self.assertRaisesRegex(AssertionError, "corrections"):
            verifier.verify(d, raw, z, {**y, "corrections": y["corrections"] + 0.25})
