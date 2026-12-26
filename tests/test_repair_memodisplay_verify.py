"""Synthetic R7685 one-display controls."""

import unittest

import numpy as np
import rtm_repair_memodisplay_verify as audit


def _fixture():
    off = np.zeros((1024, 2))
    off[:, 0] = 4
    logits = np.zeros((4, 8, 1024, 2))
    fixed = np.zeros((4, 1024, 2))
    for w, (a, b) in enumerate(np.ndindex(2, 2)):
        for offset, (l, r, rev) in enumerate(np.ndindex(2, 2, 2)):
            target = 1 - 2 * (a ^ b ^ l ^ r ^ rev)
            logits[w, 0, offset::8, 0] = 4 + target
            logits[w, 1:4, offset::8, 0] = 4 - target
            fixed[w, offset::8, 0] = -target
    return [
        {"off": s * off, "logits": s * logits, "fixedLogits": s * fixed}
        for s in (1, -1)
    ]


class MemoDisplayVerify(unittest.TestCase):
    def test_all_ten_contrasts_and_mirrored_models(self):
        raw = _fixture()
        vote = audit.decisions(raw)
        np.testing.assert_array_equal(
            vote[0, 0, 0], [1, 1, 1, -1, 0, -1, -1, -1, 1, -1]
        )
        np.testing.assert_array_equal(vote[0, 0, 1], [1, -1, -1, 1, 0, -1, 1, -1, 1, 1])
        np.testing.assert_array_equal(vote[1], -vote[0])
        base = np.array([0.5, 1.0, 1.0, 0.0, 0.5, 0.5, 0.0, 0.5, 0.5, 0.0])
        scores = np.stack((base, 1 - base))
        y = {
            "overall": scores,
            "groups": np.repeat(scores[:, None], 16, axis=1),
            "language": np.repeat(scores[:, None], 2, axis=1),
            "disagree": np.array([[1.0, 0, 0, 0, 0, 1, 0, 1, 1, 0]] * 2),
        }
        audit.verify(raw, {"vote": vote}, y)
        with self.assertRaises(AssertionError):
            audit.verify(raw, {"vote": vote}, dict(y, disagree=1 - y["disagree"]))
        vote[0, 1, 4, 1] = 0
        with self.assertRaises(AssertionError):
            audit.verify(raw, {"vote": vote}, y)

    def test_tie_and_half_point_denominators(self):
        raw = _fixture()
        raw[0]["fixedLogits"][0, 0, 0] = 1e-12
        vote = audit.decisions(raw)
        self.assertEqual(vote[0, 0, 0, 6], 0)
        result = audit.recount(vote)
        self.assertEqual(result["overall"][0, 6], 0.5 / 4096)
        self.assertEqual(result["groups"][0, 0, 6], 0.5 / 256)
        self.assertEqual(result["language"][0, 0, 6], 0.5 / 2048)
        self.assertEqual(result["disagree"][0, 6], 1 / 2048)
        raw[0]["fixedLogits"][0, 1, 0] = -1e-12
        result = audit.recount(audit.decisions(raw))
        self.assertEqual(result["disagree"][0, 6], 0)
        self.assertEqual(result["overall"][0, 6], 1 / 4096)

    def test_individual_display_scores_do_not_use_margin_size(self):
        raw = _fixture()
        # Both calls choose A. A paired gap of 8 would incorrectly count
        # two correct displays instead of just the first.
        raw[0]["fixedLogits"][0, :2, 0] = [10, 2]
        y = audit.recount(audit.decisions(raw))
        self.assertEqual(y["overall"][0, 6], 1 / 4096)
        self.assertEqual(y["disagree"][0, 6], 1 / 2048)

    def test_promote_to_float64_before_subtraction(self):
        raw = _fixture()
        r = raw[0]
        r["off"] = r["off"].astype(np.float32)
        r["logits"] = r["logits"].astype(np.float32)
        r["off"][0] = [2**25, 0]
        r["logits"][0, 0, 0] = [2**25, 1]
        self.assertEqual(audit.decisions(raw)[0, 0, 0, 1], -1)
        r["off"][1, 0] = np.nan
        with self.assertRaises(ValueError):
            audit.decisions(raw)
        with self.assertRaises(ValueError):
            audit.decisions(raw[1:])


if __name__ == "__main__":
    unittest.main()
