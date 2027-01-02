"""Synthetic parity, display reversal and hidden-state controls for R7628."""

import unittest

import numpy as np
import rtm_repair_memojoin_verify as audit


def _fixture():
    phi = np.tile(np.eye(2), (32, 2, 2, 1, 1))
    old = phi.copy()
    old[:, 0, 0] = phi[:, 0, 0, ::-1]
    # A fixed preference for the first answer dominates all full predictions.
    off = np.zeros((512, 2))
    off[1::2, 1] = 5
    logits = np.broadcast_to(off, (4, 7, 512, 2)).copy()
    for world, (a, b) in enumerate(np.ndindex(2, 2)):
        for j, (lf, rf) in enumerate(np.ndindex(2, 2)):
            left = 1 - 2 * (lf ^ a)
            right = 1 - 2 * (rf ^ b)
            target = left * right
            # Every fourth pair of displays shares these two candidate orders.
            logits[world, :, 2 * j :: 8, 0] = np.array(
                [
                    left + right + 3 * target,
                    left,
                    right,
                    -3 * target,
                    target - 5,
                    0,
                    left,
                ]
            )[:, None]
    return {"testPhi": phi, "oldPhi": old}, [
        {"logits": logits.copy(), "off": off.copy()} for _ in range(2)
    ]


class MemoJoinVerify(unittest.TestCase):
    def test_pure_parity_and_all_controls(self):
        d, raw = _fixture()
        votes = audit.decisions(d, raw)
        y = audit.recount(votes)
        np.testing.assert_array_equal(
            y["expected"],
            [[1, 0.5, 0, 1, 1, 0, 0.5, 0.5, 1, 0.5, 0.5, 0.5, 0.5, 0.5]] * 2,
        )
        np.testing.assert_array_equal(votes[0, 0, 0, :, 0], [1, -1, -1, 1])
        np.testing.assert_array_equal(votes[1, 31, 5, :, 4], [-1, 1, 1, -1])
        np.testing.assert_array_equal(votes[1, 31, 6, :, 9], [-1, -1, 1, 1])
        np.testing.assert_array_equal(votes[1, 31, 7, :, 10], [-1, 1, -1, 1])
        audit.verify(d, raw, {"vote": votes}, y)
        with self.assertRaises(AssertionError):
            audit.verify(d, raw, {"vote": -votes}, y)
        with self.assertRaises(AssertionError):
            audit.verify(
                d, raw, {"vote": votes}, dict(y, groups=np.zeros_like(y["groups"]))
            )

    def test_no_doubling_or_halving_at_boundary(self):
        d, raw = _fixture()
        phi = d["testPhi"]
        phi[0, 0, 0, 0] = [1e-12, 0]
        phi[0, 0, 0, 1] = [0, 1.1e-12]
        raw[0]["logits"][0, 4, 0:2] = [[1e-12, 0], [0, 0]]
        raw[0]["logits"][1, 4, 0:2] = [[0, 0], [1.1e-12, 0]]
        votes = audit.decisions(d, raw)
        np.testing.assert_array_equal(votes[0, 0, 0, :, 4], [0, 0, -1, 1])
        np.testing.assert_array_equal(votes[0, 0, 0, :2, 3], [0, -1])

    def test_group_and_language_indexing(self):
        d, raw = _fixture()
        item, lang, lf, rf = 19, 1, 1, 0
        row = 16 * item + 8 * lang + 4 * lf + 2 * rf
        # Only this one paired vote moves in the raw bilinear control.
        raw[1]["logits"][0, 4, row + 1, 1] += 2
        vote = audit.decisions(d, raw)
        y = audit.recount(vote)
        self.assertEqual(y["groups"][1, 4, 3], 1 - 1 / 128)
        self.assertEqual(y["language"][1, 1, 3], 1 - 1 / 512)
        self.assertEqual(y["expected"][1, 3], 1 - 1 / 1024)
        self.assertEqual(y["expected"][0, 3], 1)

    def test_unseen_rule_cannot_change_single_record_logits(self):
        for world, method in ((1, 1), (2, 2)):
            d, raw = _fixture()
            # A common increment cancels in every A-B gap.
            raw[1]["logits"][world, method, 0] += 1
            with self.assertRaises(AssertionError):
                audit.decisions(d, raw)

    def test_linear_sum_can_beat_chance_without_an_interaction(self):
        d, raw = _fixture()
        for r in raw:
            r["logits"][:, 1, ::2, 0] -= 1
            r["logits"][:, 0] = r["logits"][:, 1] + r["logits"][:, 2] - r["off"]
        v = audit.decisions(d, raw)
        np.testing.assert_array_equal(v[..., 8], 0)
        np.testing.assert_array_equal(v[..., 0], v[..., 1])
        y = audit.recount(v)
        np.testing.assert_array_equal(y["expected"][:, 1], 0.75)
        np.testing.assert_array_equal(y["expected"][:, 9:12], 0.5)

    def test_bad_capture(self):
        d, raw = _fixture()
        raw[0]["off"][0, 1] = np.nan
        with self.assertRaises(ValueError):
            audit.decisions(d, raw)
        with self.assertRaises(ValueError):
            audit._cosines(np.ones((32, 2, 2, 3, 8)))


if __name__ == "__main__":
    unittest.main()
