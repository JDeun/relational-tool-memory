"""Synthetic checks of R7905 with zeroed inputs and explicitly enumerated errors."""

import unittest
from functools import lru_cache

import numpy as np
import rtm_repair_memomasknum_verify as verifier
import test_repair_memoprecise_verify as prior
from test_repair_memorevise_verify import _scores as enumerate_scores


@lru_cache(maxsize=1)
def _inputs():
    d, raw, old, _ = prior._inputs()
    rng = np.random.default_rng(7905)
    records = []
    for i, r in enumerate(raw):
        logits = np.concatenate(
            (r["logits"], rng.normal(size=(64, 2, 2, 2, 2, 1, 2))), -2
        )
        control = np.zeros((2, 120, 4))
        control[:, :, 1] = np.array([0.001, 0.019])[:, None]
        control[1, : 6 + i, 3] = 1
        records.append({**r, "logits": logits, "control": control})
    gaps = np.stack([r["logits"] for r in records]) @ np.array([1.0, -1.0])
    paired = (gaps[..., 0, :] - gaps[..., 1, :]) / 2
    key = d["testKey"][..., 0, :, :].copy()
    key[..., 19:33] = 0.0
    masked = key.reshape(64, 2, 2, 2, 171) @ old["coef"]
    m = np.concatenate(
        (
            paired,
            np.broadcast_to(masked, paired.shape[:-1])[..., None],
            old["margins"][..., 13:],
        ),
        axis=-1,
    )
    vote = np.where(abs(m) <= 1e-12, 0, np.sign(m)).astype(np.int8)
    z = {**old, "margins": m, "vote": vote}
    # Use two overlapping 15-reader panels to reuse the independent error
    # enumeration and correction oracle without slicing off the new controls.
    y = enumerate_scores(vote[..., :15], d["runs"])
    rest = enumerate_scores(vote[..., 4:], d["runs"])
    for k, value in y.items():
        axis = -2 if k == "corrections" else -1
        y[k] = np.concatenate(
            (value, np.take(rest[k], range(11, 15), axis=axis)), axis=axis
        )
    y.update(
        overall=y["groups"].mean(1),
        kl=np.array([[0.001, 0.019], [0.001, 0.019]]),
        changed=np.array([[0.0, 6 / 120], [0.0, 7 / 120]]),
        preserved=np.array([True, False]),
    )
    return d, records, z, y


class TestMaskNum(unittest.TestCase):
    def test_full_replay(self):
        d, raw, z, y = _inputs()
        result = verifier.verify(d, raw, z, y)
        for k, val in result.items():
            np.testing.assert_allclose(val, y[k], atol=1e-14, rtol=0)
        self.assertGreater(
            abs(z["margins"][..., 14] - z["margins"][..., 15]).max(), 0.01
        )

    def test_exact_mask_boundaries(self):
        x = np.eye(171).reshape(171, 3, 57)
        coef = np.arange(1, 172, dtype=float)
        expected = coef.copy()
        expected.reshape(3, 57)[:, 19:33] = 0
        np.testing.assert_array_equal(verifier._masked(x, coef), expected)
        np.testing.assert_array_equal(coef, np.arange(1, 172))

    def test_corruption(self):
        d, raw, z, y = _inputs()
        margins = z["margins"].copy()
        margins[..., 14] = margins[..., 15]
        with self.assertRaisesRegex(AssertionError, "margins"):
            verifier.verify(d, raw, {**z, "margins": margins}, y)
        with self.assertRaisesRegex(AssertionError, "preserved"):
            verifier.verify(d, raw, z, {**y, "preserved": np.ones(2, bool)})
        for k in ("live", "restored", "restoredCheck"):
            broken = raw[0][k].copy()
            broken.flat[-1] += 0.1
            with self.subTest(k=k), self.assertRaises(AssertionError):
                verifier._trace14({**raw[0], k: broken})
        # Logits within tolerance must still preserve the answer decision.
        blank = {k: np.zeros_like(x) for k, x in raw[0].items()}
        blank["live"].flat[0] = 0.001
        with self.assertRaises(AssertionError):
            verifier._trace14(blank)

    def test_general_displays_checked_separately(self):
        _, raw, _, _ = _inputs()
        for col, value in ((0, 1e-8), (1, 0.03)):
            altered = raw[0]["control"].copy()
            altered[0, :, col] = value
            result = verifier._general([{**raw[0], "control": altered}, raw[1]])
            self.assertFalse(result["preserved"].any())
