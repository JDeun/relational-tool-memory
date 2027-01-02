"""Artificial full and shortened flow traces without a model or answer data."""

import json
import unittest

import numpy as np
from rtm_repair_memodaydory_flow_verify import verify


def _finish(data, arm):
    scores = data["score"][arm]
    strong = (abs(scores) >= 0.25) if arm != 17 else np.zeros_like(scores, dtype=bool)
    sent = np.zeros_like(strong)
    answer = scores > 0
    for batch, i in np.ndindex(8, 8):
        r = float(data["raw"][arm, batch, i // 2])
        source = i ^ 1
        if not strong[batch, i] and strong[batch, source] and abs(r) >= 0.25:
            sent[batch, i] = True
            answer[batch, i] = answer[batch, source] != (r > 0)
    pending = ~(strong | sent)
    tail = data["tail"][arm]
    reference = {11: 17, 18: 2}.get(arm, 0)
    if arm != 17:
        tail[:] = data["tail"][reference]
    tail[~pending] = 0
    final = np.where(pending, tail + data["change"][arm], 0)
    answer[pending] = final[pending] > 0
    data["strong"][arm] = strong
    data["sent"][arm] = sent
    data["pending"][arm] = pending
    data["bits"][arm] = answer
    data["final"][arm] = final


def _fixture(strength=0.125):
    data = {
        k: np.zeros((19, 8, 8), bool) for k in ("strong", "sent", "pending", "bits")
    }
    for name in ("orientation", "amplitude", "score", "change", "tail", "final"):
        data[name] = np.zeros((19, 8, 8), np.float32)
    for name in ("gate", "raw", "soft"):
        data[name] = np.zeros((19, 8, 4), np.float32)
    for name in ("h42", "delta", "post"):
        data[name] = np.zeros((19, 8, 8, 3), np.float32)
    h = np.eye(3, dtype=np.float32)[[0, 1, 1, 1, 2, 1, 0, 2]]
    data["h42"][:] = h
    relation = np.zeros(8, dtype=np.float32)
    relation[-1] = strength
    theta = np.array([0.25, 0.1, -0.4, 0], np.float32)
    params = {
        "vector": np.array([1, 0, 0], np.float32),
        "direct": np.array([-2, 1, 0], np.float32),
        "mean": np.array(0.75, np.float32),
    }
    data["tail"][0] = np.array([0.1, 0.2, 0, 0.01, 0.2, -0.4, 0.8, -0.7], np.float32)
    data["tail"][17] = data["tail"][0] + np.float32(0.2)
    data["tail"][2] = data["tail"][0] - np.float32(0.1)
    for arm in range(11, 19):
        r = 0 if arm == 16 else strength
        g = max(-1, min(1, r)) if abs(r) >= 0.25 else 0
        soft = g if arm == 18 or abs(r) >= 0.25 else 4 * r * abs(r)
        data["raw"][arm] = r
        data["gate"][arm] = g
        data["soft"][arm] = soft
        data["orientation"][arm] = h @ theta[:3]
        # Hand-computed pair votes for the positive and negative relation.
        signs = (
            [1, -1, 0, 0, -1, 1, 1, -1] if soft >= 0 else [1, 1, 1, 1, -1, -1, -1, -1]
        )
        amp = np.array(signs, np.float32) * np.float32(0.05 * abs(soft))
        data["amplitude"][arm] = amp
        delta = np.zeros_like(h)
        delta[:, 0] = -amp if arm == 15 else amp
        if arm in (11, 15, 17, 18):
            data["delta"][arm] = delta
        data["post"][arm] = h + data["delta"][arm]
        read = h + delta
        data["score"][arm] = (read @ theta[:3]) / np.linalg.norm(read, axis=1)
        if arm == 13:
            data["change"][arm] = amp * 0.75
        if arm == 14:
            data["change"][arm] = amp * (h @ params["direct"])
        _finish(data, arm)
    return data, relation, theta, params


class FlowVerifyTest(unittest.TestCase):
    def test_weak_write_does_not_allow_transfer(self):
        data, r, t, p = _fixture()
        summary = verify(data, r, t, p)
        json.dumps(summary, allow_nan=False)
        self.assertTrue(summary["verified"])
        self.assertFalse(data["sent"][11].any())
        self.assertEqual(summary["arms"]["11"]["writtenRows"], 48)
        self.assertEqual(summary["arms"]["17"]["pendingRows"], 64)
        self.assertEqual(summary["arms"]["18"]["writtenRows"], 0)
        self.assertEqual(summary["arms"]["12"]["writtenRows"], 0)
        self.assertEqual(summary["compactSignChanges"], 0)
        self.assertEqual(summary["exitMismatches"], 0)

    def test_signed_gate_clipping_and_erase(self):
        for value in (-2, -0.25, -0.125, 0, 0.25, 2):
            with self.subTest(value=value):
                raw, r, t, p = _fixture(value)
                summary = verify(raw, r, t, p)
                self.assertEqual(summary["arms"]["16"]["activeRows"], 0)
                self.assertEqual(bool(raw["sent"][11].any()), abs(value) >= 0.25)

    def test_boundary_crossings_are_reported(self):
        raw, r, t, p = _fixture()
        raw["score"][12, 0, 0] = np.nextafter(np.float32(0.25), np.float32(0))
        _finish(raw, 12)
        raw["tail"][12, 0, 2] = 1e-5
        raw["final"][12, 0, 2] = 1e-5
        raw["bits"][12, 0, 2] = True
        summary = verify(raw, r, t, p)
        self.assertEqual(summary["exitMismatches"], 1)
        self.assertEqual(summary["pendingMismatches"], 1)
        self.assertEqual(summary["compactSignChanges"], 1)
        self.assertEqual(summary["arms"]["12"]["compactSignChanges"], 1)
        raw["tail"][12, 0, 2] = raw["final"][12, 0, 2] = 0.001
        with self.assertRaises(ValueError):
            verify(raw, r, t, p)

    def test_corrupt_masks_writes_and_decisions(self):
        for name, arm in (
            ("raw", 11),
            ("gate", 11),
            ("soft", 18),
            ("orientation", 13),
            ("score", 11),
            ("score", 12),
            ("bits", 13),
            ("bits", 11),
            ("amplitude", 14),
            ("delta", 15),
            ("delta", 16),
            ("post", 14),
            ("change", 13),
            ("change", 14),
            ("pending", 11),
            ("strong", 17),
            ("sent", 18),
            ("tail", 11),
            ("final", 12),
            ("h42", 0),
        ):
            with self.subTest(name=name, arm=arm):
                data, r, t, p = _fixture(-0.25)
                part = data[name][arm]
                if part.dtype == bool:
                    part.flat[0] ^= True
                else:
                    part.flat[0] += 0.05
                with self.assertRaises(ValueError):
                    verify(data, r, t, p)

    def test_missing_and_malformed(self):
        for key in ("pending", "score", "orientation", "post", "amplitude"):
            data, r, t, p = _fixture()
            data[key] = data[key][:18]
            with self.assertRaises(ValueError):
                verify(data, r, t, p)
        raw, r, t, p = _fixture()
        with self.assertRaises(ValueError):
            verify(raw, r.astype(float), t, p)
        with self.assertRaises(ValueError):
            verify(raw, r, t, {**p, "vector": p["vector"] * 2})
        raw["post"][16, 1, 2, 2] = np.nan
        with self.assertRaises(ValueError):
            verify(raw, r, t, p)


if __name__ == "__main__":
    unittest.main()
