"""R7863. Time-swapped synthetic records and paired correction endpoints."""

import unittest
from functools import lru_cache

import numpy as np
import rtm_repair_memocalc_feature as features
import rtm_repair_memorevise_verify as v
import test_repair_memopick_verify as earlier


@lru_cache(maxsize=1)
def _inputs():
    # All data here are synthetic, including the training weights reused
    # from the earlier unit test. H alone ties in the first tool, P in the next.
    before, _ = earlier._inputs()
    rows = before["runs"][:4, [0, 1, 3]].copy()
    rows[1] = before["runs"][1, [2, 0, 3]]
    key = np.empty((4, 2, 2, 2, 2, 3, 19))
    count = np.empty((4, 2, 2, 2, 2, 3, 3, 2), np.int64)
    for i, t, h, b, swap in np.ndindex(4, 2, 2, 2, 2):
        first = (rows[i, t, 0], rows[i, t, 1 + h])
        second = (rows[i, 1 - t, 0], rows[i, 1 - t, 1 + b])
        for k, observed in enumerate(([first], [second], [first, second])):
            _, key[i, t, h, b, swap, k], count[i, t, h, b, swap, k] = (
                features.materialize(observed, rows[i, 2], swap)
            )
    d = {k: before[k] for k in ("trainKey", "trainMass", "coef")}
    d.update(
        runs=np.concatenate([rows] * 16),
        testKey=np.concatenate([key] * 16),
        support=np.concatenate([count] * 16),
    )
    rng = np.random.default_rng(7863)
    raw = []
    for _ in range(2):
        logits = rng.normal(size=(64, 2, 2, 2, 2, 12, 2)).astype(np.float32)
        live = logits[..., 0, :]
        clean = live.reshape(64, 2, 4, 2, 2)[:, :, [0, 3]].reshape(-1, 2)
        raw.append(
            {
                "logits": logits,
                "live": live.copy(),
                "restored": clean.copy(),
                "restoredCheck": clean.copy(),
            }
        )
    return d, raw


def _oracle(d, raw):
    # Reuse the synthetic normal-equation oracle for the first eight
    # ablations and three numeric controls. Insert the four new ablations.
    subset = [{"logits": r["logits"][..., :8, :]} for r in raw]
    old = earlier._predictions(d, subset)["margins"]
    gaps = np.stack([r["logits"][..., 8:, :] for r in raw]).astype(float) @ np.array(
        [1.0, -1.0]
    )
    extra = (gaps[..., 0, :] - gaps[..., 1, :]) / 2
    margins = np.concatenate((old[..., :8], extra, old[..., 8:]), axis=-1)
    vote = np.where(abs(margins) > 1e-12, np.sign(margins), 0).astype(np.int8)
    x = d["trainKey"].reshape(1024, 57)
    w = 4 * d["trainMass"]
    beta = np.linalg.solve(
        x.T @ (w.sum(1)[:, None] * x) + np.eye(57), x.T @ (w[:, 0] - w[:, 1])
    )
    return {"margins": margins, "vote": vote, "coef": beta}


def _scores(votes, runs):
    out = np.zeros((2, 64, 4, 15))

    def score(t, truth, h, b):
        raw = votes[:, :, t, h, b]
        return (raw == 1 - 2 * truth) + 0.5 * (raw == 0)

    for k, (past, recent) in enumerate(
        ((0, 0), (0.25, 0.1), (0.1, 0.25), (0.25, 0.25))
    ):
        for t, truth, a, b in np.ndindex(2, 2, 2, 2):
            p = 0.25 * (past if a else 1 - past) * (recent if b else 1 - recent)
            out[:, :, k] += p * score(t, truth, truth ^ a, truth ^ b)
    changes = np.zeros((2, 16, 2, 15, 4))
    for t, truth, slot in np.ndindex(2, 2, 2):
        current = score(t, truth, truth, truth)
        wrong = score(t, truth, truth ^ (slot == 0), truth ^ (slot == 1))
        for i in range(64):
            if runs[i, t ^ slot, 1] == runs[i, t ^ slot, 2]:
                continue
            a = wrong[:, i]
            b = current[:, i]
            changes[:, i // 4, slot] += (
                np.stack([a, b, np.maximum(a, b) - a, np.maximum(a, b) - b], axis=-1)
                / 12
            )
    return {
        "groups": out.reshape(2, 16, 4, 4, 15).mean(2),
        "summary": out.mean((1, 2)),
        "corrections": changes,
    }


class TestRevise(unittest.TestCase):
    def test_full_replay(self):
        d, raw = _inputs()
        z = _oracle(d, raw)
        y = _scores(z["vote"], d["runs"])
        metrics = v.verify(d, raw, z, y)
        for k in y:
            np.testing.assert_allclose(y[k], metrics[k], atol=1e-14, rtol=0)

    def test_correction_sign_and_half_points(self):
        d, _ = _inputs()
        votes = np.zeros((2, 64, 2, 2, 2, 15), np.int8)
        votes[..., 0] = np.array([1, -1])[:, None]
        votes[..., 1] = np.array([1, -1])
        votes[:, :, :, 0, 0, 2] = 1
        votes[:, :, :, 1, 1, 2] = -1
        votes[:, :, :, 1, 0, 3] = -1
        votes[:, :, :, 0, 1, 3] = 1
        groups = v._regimes(votes)
        np.testing.assert_allclose(
            groups[0, 0, :, :2], [[1, 1], [0.75, 0.9], [0.9, 0.75], [0.75, 0.75]]
        )
        change = v._corrections(d["runs"], votes)
        np.testing.assert_array_equal(change[0, 0, 0, 0], [0, 1, 1, 0])
        np.testing.assert_array_equal(change[0, 0, 1, 0], [1, 1, 0, 0])
        np.testing.assert_array_equal(change[0, 0, 1, 1], [0, 1, 1, 0])
        np.testing.assert_array_equal(change[0, 0, 1, 2], [0.5, 1, 0.5, 0])
        np.testing.assert_array_equal(change[0, 0, 1, 3], [1, 0.5, 0, 0.5])

    def test_corrupt_repaired_or_live_logits(self):
        _, raw = _inputs()
        for key in ("live", "restored", "restoredCheck"):
            data = raw[1][key].copy()
            data.flat[4] += 0.01
            with self.subTest(key=key), self.assertRaises(AssertionError):
                v._trace({**raw[1], key: data})
        # A vote change violates the restoration rule even inside the logit tolerance.
        traces = {k: np.zeros_like(a) for k, a in raw[0].items()}
        traces["restoredCheck"][0, 0] = 0.001
        with self.assertRaises(AssertionError):
            v._trace(traces)

    def test_wrong_time_or_slot(self):
        d, raw = _inputs()
        with self.assertRaises(AssertionError):
            v._evidence({**d, "testKey": d["testKey"][:, ::-1]})
        z = _oracle(d, raw)
        y = _scores(z["vote"], d["runs"])
        y["corrections"][0, 1, 1, 2, 0] += 0.01
        with self.assertRaises(AssertionError):
            v.verify(d, raw, z, y)
