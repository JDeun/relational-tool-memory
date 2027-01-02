"""Synthetic four-sign, amplitude and control checks for R7709."""

import unittest

import numpy as np
import rtm_repair_memopolar_verify as audit


def _fixture():
    pos = np.tile(np.eye(2), (64, 2, 2, 1, 1))
    numeric = np.zeros_like(pos)
    numeric[:, 0, 0] = 0.5 * np.eye(2)[::-1]
    numeric[:, 0, 1] = np.eye(2)
    d = {"testPhi": np.concatenate((pos, numeric), -1), "oldPhi": pos}
    x = np.zeros((4, 25, 1024, 2), np.float32)
    off = np.zeros((1024, 2), np.float32)
    off[:, 0] = 5
    side = np.zeros((4, 1024, 2), np.float32)
    for w, (a, b) in enumerate(np.ndindex(2, 2)):
        for k, (lf, rf, rev) in enumerate(np.ndindex(2, 2, 2)):
            left = 1 - 2 * (a ^ lf)
            right = 1 - 2 * (b ^ rf)
            t = left * right * (1 - 2 * rev)
            # The two external contrasts have opposite signs. The relation
            # contribution is additive, so its symmetric contrast vanishes.
            x[w, :, k::8, 0] = np.array(
                [
                    5 + 3 * t,
                    5 - 6 * t,
                    5 - 2 * t,
                    5 + t,
                    4,
                    4,
                    5 - 3 * t,
                    5 - 7 * t,
                    5 - 3 * t,
                    5 + t,
                    5,
                    5,
                    -t,
                    t,
                    t,
                    -t,
                    7,
                    3,
                    1,
                    -3,
                    5 + 0.75 * t,
                    5 - 1.5 * t,
                    5 - 0.5 * t,
                    5 + 0.25 * t,
                    t,
                ]
            )[:, None]
            side[w, k::8] = [left, right]
    return d, [
        {"off": s * off, "logits": s * x, "sideLogit": side * [s, 1]} for s in (1, -1)
    ]


class MemoPolarVerify(unittest.TestCase):
    def test_twenty_methods_and_all_scores(self):
        d, raw = _fixture()
        vote = audit.decisions(d, raw)
        np.testing.assert_array_equal(
            vote[0, 0, 0],
            [1, 1, 1, 1, -1, 1, 1, 1, 1, -1, 1, -1, 1, 1, -1, 0, 1, 1, 1, -1],
        )
        np.testing.assert_array_equal(
            vote[0, 0, 1],
            [-1, -1, 1, -1, -1, 1, 1, 1, -1, 1, -1, 1, -1, -1, 1, 0, -1, -1, -1, 1],
        )
        first = np.array(
            [1, 1, 0.5, 1, 0.5, 0.5, 0.5, 0.5, 1, 0, 1, 0, 1, 1, 0, 0.5, 1, 1, 1, 0]
        )
        second = 1 - first
        second[11:13] = first[11:13]
        overall = np.stack([first, second])
        disagree = np.zeros((2, 20))
        disagree[:, [2, 4, 5, 6, 7]] = 1
        y = {
            "overall": overall,
            "language": np.repeat(overall[:, None], 2, axis=1),
            "groups": np.repeat(overall[:, None], 16, axis=1),
            "disagree": disagree,
        }
        audit.verify(d, raw, {"vote": vote}, y)
        with self.assertRaises(AssertionError):
            audit.verify(d, raw, {"vote": vote}, dict(y, disagree=1 - disagree))
        vote[1, 3, 101, 19] *= -1
        with self.assertRaises(AssertionError):
            audit.verify(d, raw, {"vote": vote}, y)

    def test_mixed_contrast_cancels_arbitrary_single_side_terms(self):
        d, raw = _fixture()
        before = audit.decisions(d, raw)
        raw[0]["logits"][:, :4, :, 0] += np.array([31, 23, 18, 10])[:, None]
        after = audit.decisions(d, raw)
        np.testing.assert_array_equal(before[..., 0], after[..., 0])
        self.assertFalse(np.array_equal(before[..., 1], after[..., 1]))

    def test_half_amplitude_uses_its_own_trace_and_divides_before_tie(self):
        d, raw = _fixture()
        before = audit.decisions(d, raw)
        x = raw[0]["logits"]
        x[0, 20:24, 0, 0] = [3e-12, 0, 0, 0]
        after = audit.decisions(d, raw)
        self.assertEqual(after[0, 0, 0, 16], 0)
        self.assertEqual(np.count_nonzero(after != before), 1)
        scores = audit.recount(after)
        self.assertEqual(scores["overall"][0, 16], 1 - 0.5 / 4096)
        self.assertEqual(scores["groups"][0, 0, 16], 1 - 0.5 / 256)
        self.assertEqual(scores["language"][0, 0, 16], 1 - 0.5 / 2048)
        self.assertEqual(scores["disagree"][0, 16], 1 / 2048)
        x[0, 20, 0, 0] = -5e-12
        self.assertEqual(audit.decisions(d, raw)[0, 0, 0, 16], -1)

    def test_float64_gaps_and_validation(self):
        d, raw = _fixture()
        x = raw[0]["logits"]
        x[0, :4, 0] = [[2**25, 1], [2**25, 0], [0, 0], [0, 0]]
        self.assertEqual(audit.decisions(d, raw)[0, 0, 0, 0], -1)
        raw[0]["sideLogit"][0, 0, 0] = np.nan
        with self.assertRaises(ValueError):
            audit.decisions(d, raw)
        with self.assertRaises(ValueError):
            audit.decisions(d, raw[:1])


if __name__ == "__main__":
    unittest.main()
