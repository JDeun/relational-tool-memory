"""Synthetic noisy reports and separate scalar calculations for R8175."""

import unittest

import numpy as np
from rtm_repair_memolinknoise_replay import replay

_OLD = np.array([1, 0, 0, 1, 0, 2, 0, 0]) / 4
_NEW = np.array([0, 1, 1, 0, 1, 0, 1, 1]) / 5
# Rows are rules. Columns are the known source codes 00, 01, 10 and 11.
_MAPS = np.array(
    [
        [0, 0, 0, 0],
        [0, 0, 0, 3],
        [0, 2, 1, 0],
        [0, 2, 1, 3],
        [0, 1, 2, 0],
        [0, 1, 2, 3],
        [0, 3, 3, 0],
        [0, 3, 3, 3],
    ]
)
_FUTURE = np.eye(4)[_MAPS[:, 1:]]


def _decide(source, rule, recheck):
    # Scalar factorized reference. A source query leaves future predictions
    # unchanged, while a rule check can affect all three future situations.
    def joint(p, r):
        current = np.bincount(_MAPS.ravel(), (r[:, None] * p).ravel(), minlength=4)
        future = p.sum() * (r @ _FUTURE.reshape(8, 12)).reshape(3, 4)
        return current, future

    def branch(q, value):
        if q < 2:
            return source * ((np.arange(4) >> (1 - q)) % 2 == value), rule
        shift = {4: 0, 5: 2, 6: 1}[q]
        return source, rule * ((np.arange(8) >> shift) % 2 == value)

    scores = {}
    for q in [0, 1, 4, 5, 6] if recheck else [0, 1, 4]:
        scores[q] = 0
        for bit in (0, 1):
            mass, future = joint(*branch(q, bit))
            scores[q] += (mass.max() + future.max(axis=1).mean()) / 2
    q = min(i for i in scores if scores[i] >= max(scores.values()) - 1e-12)
    # The exact source and rule are 00 and 000. At the start of each
    # stream both noisy reports are therefore contradicted by a recheck.
    reply = 0
    p, r = branch(q, reply)
    p, r = p / p.sum(), r / r.sum()
    now, future = joint(p, r)
    return (
        q,
        reply,
        r,
        (now >= now.max() - 1e-12).argmax(),
        (future >= future.max(1, keepdims=True) - 1e-12).argmax(1),
    )


def fixture():
    rows = np.arange(8192)
    start = rows % 256 == 0
    independent = rows // 256 % 2 == 1
    calibration = np.zeros((8192, 4, 2), dtype=np.int64)
    calibration[independent, 0, 0] = 1
    # Four matching zero-error pairs give posterior odds 1 : (3/4)^4.
    shared = np.where(independent, 0, 256 / 337)
    prob = np.full((8192, 4), 0.25)
    prob[~start] = [0.55, 0.45, 0, 0]
    count = np.where(start, 0, 4)
    h = {
        "shared": shared,
        "risk": np.full((8192, 6), 0.5),
        "prior": np.empty((8192, 6, 8)),
        "posterior": np.empty((8192, 6, 8)),
        "current": np.empty((8192, 6), dtype=np.int64),
        "future": np.empty((8192, 6, 3), dtype=np.int64),
        "probe": np.tile([2, 3, 4], (8192, 6, 1)),
        "answer": np.ones((8192, 6, 3), dtype=np.int64),
    }
    h["answer"][~start, :, 1] = 0
    # Only the first count in each stream is informative. All later
    # updates reduce the deviation of the first posterior mean by 63/64.
    stable = (7**8 + 7) / (8 * (1 + 7**8))
    risk = np.array([0.25, 0.5, 0.75])
    q = stable * (1 - risk) + (1 - stable) * risk
    for is_independent in (False, True):
        stream = independent == is_independent
        w = 0 if is_independent else 256 / 337
        for method, mix in enumerate((w, w, 0, 0.5, w, None)):
            error = (
                np.array([1, 0, 0, 0])
                if mix is None
                else (
                    mix * np.array([0.75, 0, 0, 0.25])
                    + (1 - mix) * np.array([9, 3, 3, 1]) / 16
                )
            )
            first = np.repeat(error[::-1], 2)
            evidence = (1 - q) * (_OLD @ first) + q * (_NEW @ first)
            if method != 4:
                shift = (risk @ evidence) / evidence.sum() - 0.5
                h["risk"][stream & ~start, method] += shift * (63 / 64) ** (
                    rows[stream & ~start] % 256
                )
            for early in (False, True):
                subset = stream & (start == early)
                raw = np.repeat(error[np.arange(4) ^ (3 if early else 2)], 2)
                prior = (_OLD + _NEW) / 2
                h["prior"][subset, method] = prior
                rule = prior * raw
                decision = _decide(
                    prob[subset][0], rule / rule.sum(), method not in (1, 5)
                )
                h["probe"][subset, method, 2] = decision[0]
                h["answer"][subset, method, 2] = decision[1]
                for field, value in zip(
                    ("posterior", "current", "future"), decision[2:], strict=True
                ):
                    h[field][subset, method] = value
    return prob, count, calibration, h


class NoiseReplay(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.args = fixture()

    def test_independent_factorization_and_pre_observation_risk(self):
        current, future = replay(*self.args)
        h = self.args[-1]
        np.testing.assert_array_equal(current, h["current"])
        np.testing.assert_array_equal(future, h["future"])
        self.assertTrue(np.isin(h["probe"][..., 2], [5, 6]).any())
        self.assertFalse(np.isin(h["probe"][:, [1, 5], 2], [5, 6]).any())
        np.testing.assert_array_equal(h["risk"][::256], 0.5)
        self.assertNotEqual(h["risk"][1, 0], h["risk"][257, 0])

    def test_exact_rechecks_override_noisy_reports(self):
        h = self.args[-1]
        np.testing.assert_array_equal(h["answer"][0, 0], [1, 1, 0])
        self.assertEqual(h["probe"][0, 0, 2], 5)
        self.assertEqual(h["probe"][256, 0, 2], 6)
        np.testing.assert_array_equal(h["posterior"][0, 0, 4:], 0)
        np.testing.assert_array_equal(h["posterior"][256, 0, [2, 3, 6, 7]], 0)
        bad = h["answer"].copy()
        bad[0, 4, 2] ^= 1
        with self.assertRaisesRegex(ValueError, "exact"):
            replay(*self.args[:3], {**h, "answer": bad})

    def test_reject_changed_calibration_and_stream_estimates(self):
        prob, count, calibration, h = self.args
        changed = calibration.copy()
        changed[1, 0, 0] ^= 1
        with self.assertRaisesRegex(AssertionError, "shared"):
            replay(prob, count, changed, h)
        for name in ("risk", "prior", "posterior", "current", "future", "probe"):
            bad = h[name].copy()
            if name in ("prior", "posterior"):
                bad[0, 0] = 1 / 8
            elif name == "risk":
                bad[0, 0] = h["risk"][1, 0]
            elif name == "probe":
                bad[0, 0, 2] = 3
            else:
                bad.flat[0] ^= 1
            with self.subTest(name=name), self.assertRaisesRegex(AssertionError, name):
                replay(prob, count, calibration, {**h, name: bad})

    def test_reject_bad_reports(self):
        prob, count, calibration, h = self.args
        answer = h["answer"].copy()
        answer[0, 5, 0] ^= 1
        with self.assertRaisesRegex(ValueError, "singleton"):
            replay(prob, count, calibration, {**h, "answer": answer})
        with self.assertRaisesRegex(ValueError, "calibration"):
            replay(prob, count, calibration[:, :3], h)
        with self.assertRaisesRegex(ValueError, "prob"):
            replay(prob * 0.5, count, calibration, h)
