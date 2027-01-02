"""Synthetic attention archives for the two partial and full-damage experiments."""

import unittest

import numpy as np
from rtm_repair_memopair_audit import audit


def fixture():
    rng = np.random.default_rng(82)
    choice = rng.integers(8, size=128)
    probe = rng.choice([-1.0, 1.0], size=(256, 4))
    raw = rng.normal(size=(1024, 7)).astype(np.float32)
    raw[0] = 0
    unit = raw / np.maximum(1e-12, np.linalg.norm(raw, axis=1, keepdims=True))
    general = rng.normal(size=(120, 7)).astype(np.float32)
    partial = rng.uniform(-0.03, 0.03, size=(128, 5, 8))
    partial[0, 0] = 0  # Ensure strict ties are resolved in candidate order.
    partial[1, 0, 0] = -2
    clean = rng.uniform(-0.1, 0.1, size=(256, 4, 2))
    stale = rng.uniform(-0.1, 0.1, size=(128, 4, 2))
    public = np.zeros((256, 8, 18), np.float32)
    public[..., 5:13] = clean.reshape(256, 1, 8)
    public[..., 13:17] = probe[:, None]
    scores = np.zeros((1024, 2, 15, 8), np.float32)
    logits = rng.normal(size=(1024, 2, 15, 2)).astype(np.float32)
    prior = {"generalQuery": general.copy()}
    for i, name in enumerate(("slot", "external")):
        prior[name + "_query.weight"] = rng.normal(size=(8, 7)).astype(np.float32)
        prior[name + "_sharp"] = np.float32(0.75 + i)
        prior[name + "_trust"] = np.float32(0.5 - i / 4)
    lookup = np.array(
        [
            [-1, -1, -1, 1],
            [-1, -1, 1, -1],
            [-1, 1, -1, -1],
            [-1, 1, 1, 1],
            [1, -1, -1, 1],
            [1, -1, 1, -1],
            [1, 1, -1, -1],
            [1, 1, 1, 1],
        ]
    )

    def run(arm, bit, hist, diagnostic, reported):
        key = "external" if arm == 4 else "slot"
        sim = hist.reshape(128, 8).astype(np.float32)
        agreement = (
            np.repeat(diagnostic, 2, axis=-1) * np.tile([-1, 1], 4) * reported
        ).astype(np.float32)
        if arm == 5:
            index = np.ma.array(sim, mask=agreement < 0).argmax(axis=1)
            result = np.eye(8)[index].repeat(8, axis=0)
        else:
            evidence = (
                32 * prior[key + "_sharp"] * sim + 6 * prior[key + "_trust"] * agreement
            )
            largest = np.partition(evidence, -2, axis=1)[:, -2:]
            scale = np.maximum(0, 1 - largest[:, 1] + largest[:, 0])
            text = unit @ prior[key + "_query.weight"].T
            if arm == 3:
                text.fill(0)
            result = evidence.repeat(8, axis=0) + scale.repeat(8)[:, None] * text
        scores[:, bit, arm] = result

    for bit in (0, 1):
        sign = 2 * bit - 1
        for arm in (0, 3, 4, 5):
            run(arm, bit, partial[:, 0], lookup[choice], sign)
        run(1, bit, partial[:, 1], lookup[choice], sign)
        run(2, bit, partial[:, 2], lookup[choice], sign)
        run(6, bit, np.zeros((128, 8)), lookup[choice], sign)
        run(7, bit, partial[:, 0], lookup[choice], 0)
        run(9, bit, partial[:, 3 + bit], lookup[choice], 0)
        for arm, history in ((11, clean[128:]), (12, stale)):
            run(arm, bit, history, probe[128:], sign)
            run(arm + 2, bit, history, probe[128:], 0)
    scores[:, :, 10] = scores[:, :, 0]
    logits[:, :, 10] = logits[:, :, 0]
    for arm in (7, 8, 13, 14):
        logits[:, 1, arm] = logits[:, 0, arm]
    return {
        "testQuery": raw,
        "generalQuery": general,
        "partialchoice": choice,
        "partialpeaks": partial,
        "peak": clean,
        "probe": probe,
        "x": public,
        "stalePeak": stale,
        "scores": scores,
        "logits": logits,
    }, prior


class PairAuditTest(unittest.TestCase):
    def test_all_arms_and_report_branches(self):
        x, p = fixture()
        self.assertFalse(np.array_equal(x["scores"][:, 0, 9], x["scores"][:, 1, 9]))
        audit(x, p)
        for arm in range(15):
            with self.subTest(arm=arm):
                altered = x["scores"].copy()
                altered[11, 1, arm, 2] += 0.1
                with self.assertRaises(AssertionError):
                    audit({**x, "scores": altered}, p)

    def test_restoration_and_silent_branches_are_exact(self):
        x, p = fixture()
        for arm in (7, 8, 10, 13, 14):
            altered = x["logits"].copy()
            altered[4, 1, arm, 0] = np.nextafter(altered[4, 1, arm, 0], np.float32(100))
            with self.assertRaises(AssertionError):
                audit({**x, "logits": altered}, p)

    def test_different_prior_and_nonfinite_fields(self):
        x, p = fixture()
        for name in ("testQuery", "scores", "logits", "stalePeak", "partialpeaks"):
            altered = x[name].copy()
            altered.flat[0] = np.nan
            with self.assertRaisesRegex(ValueError, name):
                audit({**x, name: altered}, p)
        for field in ("generalQuery", "external_query.weight", "slot_query.weight"):
            altered = p[field].copy()
            altered += 1
            with self.assertRaises(AssertionError):
                audit(x, {**p, field: altered})
