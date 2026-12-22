"""R7691 synthetic factor, reversal and independent-response checks."""

import unittest

import numpy as np
import rtm_repair_memofactor_verify as audit


def _fixture():
    pos = np.tile(np.eye(2), (64, 2, 2, 1, 1))
    numeric = np.zeros_like(pos)
    # Only the left side has numeric evidence, opposing a stronger position.
    numeric[:, 0, 0] = 0.5 * np.eye(2)[::-1]
    numeric[:, 0, 1] = np.eye(2)
    d = {"testPhi": np.concatenate((pos, numeric), -1), "oldPhi": pos}
    out = np.zeros((4, 19, 1024, 2))
    off = np.zeros((1024, 2))
    off[:, 0] = 5
    side = np.zeros((4, 2, 1024, 2))
    for w, (a, b) in enumerate(np.ndindex(2, 2)):
        for i, (lf, rf, rev) in enumerate(np.ndindex(2, 2, 2)):
            left = 1 - 2 * (a ^ lf)
            right = 1 - 2 * (b ^ rf)
            t = left * right * (1 - 2 * rev)
            out[w, :, i::8, 0] = np.array(
                [
                    5 + 3 * t,
                    4,
                    4,
                    5 - t,
                    5,
                    5,
                    -5 - 3 * t,
                    -1,
                    -1,
                    4 * t,
                    0,
                    5,
                    t,
                    -t,
                    5,
                    5,
                    5,
                    31,
                    -37,
                ]
            )[:, None]
            side[w, 0, i::8] = [left, right]
            side[w, 1, i::8] = [left, -right]
    raw = [
        {"off": s * off, "logits": s * out, "sideLogit": side * [s, 1]} for s in (1, -1)
    ]
    return d, raw


class MemoFactorVerify(unittest.TestCase):
    def test_all_twenty_methods(self):
        d, raw = _fixture()
        vote = audit.decisions(d, raw)
        np.testing.assert_array_equal(
            vote[0, 0, 0],
            [1, 1, 1, -1, 1, 1, 1, -1, 1, -1, 1, 1, 0, -1, -1, -1, -1, 1, -1, -1],
        )
        np.testing.assert_array_equal(
            vote[0, 0, 1],
            [-1, 1, -1, -1, 1, 1, 1, 1, -1, 1, -1, -1, 0, 1, -1, -1, -1, -1, 1, 1],
        )
        baseline = np.array(
            [
                1,
                0.5,
                1,
                0.5,
                0.5,
                0.5,
                0.5,
                0,
                1,
                0,
                1,
                1,
                0.5,
                0,
                0.5,
                0.5,
                0.5,
                1,
                0,
                0,
            ]
        )
        other = 1 - baseline
        other[9:11] = baseline[9:11]
        scores = np.stack([baseline, other])
        disagreement = np.zeros((2, 20))
        disagreement[:, [1, 3, 4, 5, 6, 14, 15, 16]] = 1
        y = {
            "overall": scores,
            "groups": np.repeat(scores[:, None], 16, axis=1),
            "language": np.repeat(scores[:, None], 2, axis=1),
            "disagree": disagreement,
        }
        audit.verify(d, raw, {"vote": vote}, y)
        with self.assertRaises(AssertionError):
            audit.verify(d, raw, {"vote": vote}, dict(y, overall=1 - scores))
        vote[0, 3, 0, 13] *= -1
        with self.assertRaises(AssertionError):
            audit.verify(d, raw, {"vote": vote}, y)

    def test_side_product_uses_only_the_current_display(self):
        d, raw = _fixture()
        before = audit.decisions(d, raw)
        raw[0]["sideLogit"][0, 0, 0] = [2e-12, 50]
        after = audit.decisions(d, raw)
        self.assertEqual(after[0, 0, 0, 11], 0)
        self.assertEqual(np.count_nonzero(before != after), 1)
        y = audit.recount(after)
        self.assertEqual(y["overall"][0, 11], 1 - 0.5 / 4096)
        self.assertEqual(y["groups"][0, 0, 11], 1 - 0.5 / 256)
        self.assertEqual(y["language"][0, 0, 11], 1 - 0.5 / 2048)
        self.assertEqual(y["disagree"][0, 11], 1 / 2048)

    def test_float_precision_and_unused_columns(self):
        d, raw = _fixture()
        r = raw[0]
        before = audit.decisions(d, raw)
        r["logits"][:, 17:19] = 0
        np.testing.assert_array_equal(audit.decisions(d, raw), before)
        r["logits"] = r["logits"].astype(np.float32)
        r["logits"][0, 0, 0] = [2**25, 1]
        r["logits"][0, 1, 0] = [2**25, 0]
        r["logits"][0, 2, 0] = [5, 0]
        self.assertEqual(audit.decisions(d, raw)[0, 0, 0, 0], -1)

    def test_reject_malformed_sources(self):
        d, raw = _fixture()
        with self.assertRaises(ValueError):
            audit.decisions(d, raw[:1])
        raw[0]["sideLogit"][0, 0, 0, 0] = np.nan
        with self.assertRaises(ValueError):
            audit.decisions(d, raw)
        with self.assertRaises(AssertionError):
            audit.decisions(dict(d, rows=np.zeros((1024, 5))), raw)


if __name__ == "__main__":
    unittest.main()
