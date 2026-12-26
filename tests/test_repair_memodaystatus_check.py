"""Synthetic full-shape trace and one-at-a-time tampering checks."""

import unittest

import numpy as np
from rtm_repair_memodaystatus_check import inspect_trace


def fixture(correction=None):
    rng = np.random.default_rng(17)
    d = 6
    train = rng.normal(size=(2, 128, d))
    test = rng.normal(size=(2, 256, d))
    linear = rng.normal(size=(3, 2, d))
    x = test[0] - train[0].mean(0)
    x = x / np.linalg.norm(x, axis=1, keepdims=True)
    flags = np.array([[1, 1], [1, -1], [-1, 1], [-1, -1]])
    direct = np.stack([x @ v.T @ flags.T for v in linear])
    # Each model uses a different signed table; rows have unique source signs.
    z = np.stack([flags @ [2, 1], flags @ [1, -3], flags @ [-1, 2]])
    score = (np.where(np.arange(256) % 3, 1, -1)[None, :, None] * z[:, None]).astype(
        float
    )
    logits = np.zeros((3, 256, 4, 2, 8))
    logits[:, :, :, 0, 0] = score / 2
    logits[:, :, :, 1, 0] = -score / 2
    logits[..., 6] = 4.9999
    logits[..., 7] = 5
    values = np.tile(np.eye(8), (3, 256, 1, 1))
    base = np.zeros((32, 2), dtype=np.int64)
    probe = np.tile([[1, 0], [0, 1]], (16, 1))
    ids = np.stack([rng.permutation(4) for _ in range(32)])
    current = (1 - flags[ids]) // 2
    current[1::2] = current[1::2, :, ::-1]
    dates = np.tile([[1, 4], [3, 6], [7, 0], [2, 5]], (8, 1))
    sample = np.random.default_rng(865705).permutation(128)[:120]
    native = np.empty((3, 3, 120, 8))
    receipt = np.empty((3, 3, 120, 9))

    def code(p, s, damage=False):
        signs = flags[ids.ravel()[s]]
        if correction is not None:
            signs = signs * flags[correction[p, s // 4]]
            if damage:
                signs = -signs
        elif damage:
            signs = signs[::-1]
        return np.flatnonzero((flags == signs).all(axis=1))[0]

    for i, s in enumerate(sample):
        p = i * 256 // 120
        k = code(p, s)
        native[:, :2, i] = logits[:, p, k]
        for stage, state in enumerate((k, code(p, s, True), k)):
            value = score[:, p, state]
            receipt[:, stage, i, 0] = value
            day = dates[s // 4, (value < 0).astype(int)]
            receipt[:, stage, i, 1:] = np.eye(8)[day]
        native[:, 2, i] = receipt[:, 0, i, 1:]
    timer = np.random.default_rng(865704)
    order = timer.permutation(np.arange(128).tolist() * 2)
    rows = []
    for _ in range(32):
        start = timer.permutation(4)
        rows.extend(np.roll(start, i) for i in timer.permutation(4))
    pred = np.empty((128, 4, 8), dtype=np.int64)
    for p, s in enumerate(order):
        k = code(p, s)
        choice = int(score[0, p, k] < 0)
        matched = int(direct[0, p, k] < 0)
        pred[p // 8 :: 32, :, p % 8] = dates[s // 4, [choice, choice, matched, choice]]
    raw = {
        "train": train,
        "test": test,
        "off": np.zeros((256, 8)),
        "w": linear.copy(),
        "loss": np.zeros((3, 2, 384)),
        "linear": linear,
        "score": score,
        "direct": direct,
        "logits": logits,
        "values": values,
        "native": native,
        "receipt": receipt,
        "sample": sample,
        "general": np.zeros((3, 120, 4)),
        "time": np.ones((128, 4, 4)),
        "plan": np.stack(rows),
        "order": order,
        "timedPred": pred,
    }
    if correction is not None:
        raw.update(previous=-score, previousLogits=logits[:, :, :, ::-1].copy())
    return raw, {"dates": dates, "current": current, "base": base, "newProbe": probe}


class CheckTest(unittest.TestCase):
    def test_reference_and_noise(self):
        raw, ep = fixture()
        raw["native"][1, 0, 18, 1] += 0.002
        raw["receipt"][1, 1, 18, 3] += 0.001
        raw["direct"][0, 1, 3] += np.sign(raw["direct"][0, 1, 3]) * 0.0007
        raw["general"][:, :, 3] = 5.0
        out = inspect_trace(raw, ep)
        self.assertTrue(out["valid"], out)
        self.assertEqual(out["forcedFlip"], 1)
        self.assertAlmostEqual(out["nativeError"], 0.002)
        self.assertAlmostEqual(out["receiptError"], 0.001)
        self.assertAlmostEqual(out["directError"], 0.0007)
        self.assertTrue(
            all(value.shape == () and np.isfinite(value) for value in out.values())
        )

    def test_episode_correction(self):
        codes = np.random.default_rng(37).integers(4, size=(256, 32), dtype=np.uint64)
        raw, ep = fixture(codes)
        good = inspect_trace(raw, ep, correction=codes)
        self.assertTrue(good["valid"], good)
        self.assertEqual(good["previousError"], 0)
        self.assertEqual(good["previousOddError"], 0)
        self.assertEqual(good["timedFlips"], 0)
        self.assertNotIn("previousError", inspect_trace(raw, ep))
        wrong = inspect_trace(raw, ep, codes ^ 3)
        for k in ("timedFlips", "nativeFlips", "receiptFlips"):
            self.assertGreater(wrong[k], 0)
        raw["previousLogits"][2, 5, 1, 0, 0] += 10
        self.assertFalse(inspect_trace(raw, ep, codes)["valid"])

    def test_episode_damage_even_without_sign_correction(self):
        codes = np.zeros((256, 32), dtype=np.int64)
        raw, ep = fixture(codes)
        self.assertTrue(inspect_trace(raw, ep, codes)["valid"])
        raw["receipt"][:, 1] = raw["receipt"][:, 0]
        damaged = inspect_trace(raw, ep, codes)
        self.assertFalse(damaged["valid"])
        self.assertGreater(damaged["receiptFlips"], 0)
        self.assertEqual(damaged["restoreFlips"], 0)

    def test_correction_validation(self):
        codes = np.zeros((256, 32), dtype=np.int64)
        raw, ep = fixture(codes)
        for bad in (codes.astype(float), codes[:, :31], codes + 4, codes - 1):
            with self.assertRaises(ValueError):
                inspect_trace(raw, ep, bad)
        raw["previous"][0, 0, 3] = np.nan
        with self.assertRaises(ValueError):
            inspect_trace(raw, ep, codes)

    def test_tampering(self):
        raw, ep = fixture()
        for key, idx, metric in (
            ("score", (2, 255, 3), "oddError"),
            ("logits", (0, 43, 2, 1, 0), "scoreError"),
            ("linear", (0, 1, 1), "directError"),
            ("receipt", (0, 1, 19, 1), "receiptError"),
            ("receipt", (1, 2, 25, 0), "restoreError"),
            ("native", (2, 1, 0, 1), "nativeFlips"),
            ("native", (2, 2, 0, 2), "nativeError"),
            ("general", (2, 1, 0), "disabledMax"),
        ):
            with self.subTest(key=key, idx=idx):
                x = raw[key][idx]
                raw[key][idx] = x + 10
                out = inspect_trace(raw, ep)
                self.assertFalse(out["valid"], out)
                self.assertGreater(out[metric], 0)
                raw[key][idx] = x
        raw["timedPred"][-1, -1, -1] ^= 1
        self.assertEqual(inspect_trace(raw, ep)["timedFlips"], 1)

    def test_small_decision_flip(self):
        raw, ep = fixture()
        raw["native"][1, 0, 0, -2] = 5.0001
        out = inspect_trace(raw, ep)
        self.assertLess(out["nativeError"], 0.003)
        self.assertFalse(out["valid"])
        self.assertEqual(out["nativeFlips"], 1)

    def test_shape_and_schedule(self):
        raw, ep = fixture()
        for key, invalid in (
            ("train", raw["train"][0]),
            ("receipt", raw["receipt"][:, :, :119]),
            ("native", raw["native"] + np.inf),
            ("sample", np.roll(raw["sample"], 1)),
            ("plan", raw["plan"][:, ::-1]),
            ("order", raw["order"][::-1]),
        ):
            with self.assertRaises(ValueError):
                inspect_trace({**raw, key: invalid}, ep)
        with self.assertRaises(ValueError):
            inspect_trace(raw, {**ep, "newProbe": ep["base"]})
