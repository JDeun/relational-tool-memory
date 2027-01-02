"""Synthetic clean, stale, and forced-selection checks for R8257."""

import unittest

import numpy as np
from rtm_repair_memodiscount_audit import audit


def _fixture():
    rng = np.random.default_rng(25418)
    features = np.zeros((256, 8, 18), np.float32)
    features[..., :5] = rng.choice([-1, 1], (256, 8, 5))
    features[..., 5:13] = rng.uniform(-0.25, 0.4, (256, 1, 8))
    features[..., 13:17] = rng.choice([-1, 1], (256, 1, 4))
    features[128, :, 5:13] = 0
    features[128, :, 13:17] = 1
    stale = rng.uniform(-0.5, 0.5, (128, 4, 2))
    # First and last negative candidates tie only after the float32 cast.
    stale[0] = 0.25
    stale[0, 3, 0] += 1e-10
    query = rng.normal(size=(1024, 7)).astype(np.float32)
    query[-1] = 0
    unit = query / np.maximum(np.sqrt((query**2).sum(1, keepdims=True)), 1e-12)
    prior = {}
    for name, sharp, trust in (("slot", 0.8, 0.28), ("external", 0.05, -0.1)):
        prior[name + "_sharp"] = np.float32(sharp)
        prior[name + "_trust"] = np.float32(trust)
        prior[name + "_query.weight"] = rng.normal(size=(8, 7)).astype(np.float32)

    raw = features[128:, 0, 5:13].reshape(128, 4, 2)
    sign = np.array([-1, 1], np.float32)
    agreement = features[128:, 0, 13:17, None] * sign
    matches = (agreement[:, None] * sign[None, :, None, None]).reshape(128, 2, 8)
    scores = np.zeros((1024, 2, 14, 8), np.float32)
    for arm in range(14):
        if arm == 8:
            continue
        source = "external" if arm == 2 else "slot"
        peak = stale.astype(np.float32) if arm in (9, 10, 11, 13) else raw
        peak = peak.reshape(128, 1, 8)
        if arm in (12, 13):
            eligible = np.broadcast_to(peak, matches.shape).copy()
            eligible[matches < 0] = -np.inf
            best = np.eye(8)[eligible.argmax(-1)]
            scores[:, :, arm] = np.repeat(best, 8, 0)
            continue
        z = np.zeros_like(matches)
        if arm != 6:
            z += 32 * prior[source + "_sharp"] * peak
        if arm not in (7, 11):
            z += 6 * prior[source + "_trust"] * matches
        runner = np.partition(z, -2, -1)[..., -2]
        alpha = np.maximum(0, 1 - (z.max(-1) - runner))
        if arm in (4, 10):
            alpha.fill(0)
        if arm == 1:
            alpha.fill(1)
        text = unit @ prior[source + "_query.weight"].T
        scores[:, :, arm] = (
            np.repeat(z, 8, 0) + np.repeat(alpha, 8, 0)[..., None] * text[:, None]
        )

    logits = rng.normal(size=(1024, 2, 14, 2)).astype(np.float32)
    logits[:, :, 5] = logits[:, :, 0]
    for arm in (7, 8, 11):
        logits[:, 1, arm] = logits[:, 0, arm]
    return {
        "x": features,
        "stalePeak": stale,
        "testQuery": query,
        "scores": scores,
        "logits": logits,
    }, prior


class DiscountAuditTest(unittest.TestCase):
    def test_clean_stale_and_float32_tie(self):
        x, prior = _fixture()
        for arm in (12, 13):
            np.testing.assert_array_equal(x["scores"][0, :, arm].argmax(-1), [0, 1])
        audit(x, prior)

    def test_every_path_is_checked(self):
        x, prior = _fixture()
        for arm in range(14):
            with self.subTest(arm=arm), self.assertRaises(AssertionError):
                changed = x["scores"].copy()
                changed[26, :, arm, 3] += 0.01
                if arm == 0:
                    changed[26, :, 3, 3] = changed[26, :, 5, 3] = changed[26, :, 0, 3]
                audit({**x, "scores": changed}, prior)

    def test_exact_restore_reply_invariance_and_one_hot(self):
        x, prior = _fixture()
        for key, arms in (
            ("logits", (5, 7, 8, 11)),
            ("scores", (3, 5, 7, 8, 11, 12, 13)),
        ):
            for arm in arms:
                with self.subTest(key=key, arm=arm), self.assertRaises(AssertionError):
                    changed = x[key].copy()
                    changed[8, 1, arm, 0] += 1e-5
                    audit({**x, key: changed}, prior)

    def test_reject_inconsistent_features_or_prior(self):
        x, prior = _fixture()
        with self.assertRaises(AssertionError):
            audit({**x, "stalePeak": x["stalePeak"][::-1]}, prior)
        with self.assertRaises(AssertionError):
            audit(x, {**prior, "external_trust": np.float32(0.1)})
        for key in x:
            with self.subTest(key=key), self.assertRaises(ValueError):
                audit({**x, key: x[key][:-1]}, prior)
            with self.subTest(key=key), self.assertRaises(ValueError):
                bad = x[key].copy()
                bad.flat[-1] = np.nan
                audit({**x, key: bad}, prior)
        with self.assertRaises(ValueError):
            audit(x, {**prior, "slot_sharp": np.float32(np.inf)})
        x["x"][128, 0, 17] = 1
        with self.assertRaises(ValueError):
            audit(x, prior)
