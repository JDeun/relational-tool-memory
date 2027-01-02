"""Synthetic odd and even response components, without model captures."""

import unittest

import numpy as np
import rtm_repair_memoodd_verify as audit


def fixture():
    d = {
        "sign": np.asarray([[1, 1], [1, -1], [-1, 1], [-1, -1]]),
        "scale": np.array(0.05),
    }
    rows = np.array(list(np.ndindex(32, 2, 2, 2, 2)))
    polarity = 1 - 2 * (rows[:, 2] ^ rows[:, 3] ^ rows[:, 4])
    truth = np.array([1, -1, -1, 1])[:, None] * polarity
    old = np.random.default_rng(7637).integers(-1, 2, (2, 32, 8, 4, 14), dtype=np.int8)
    logits = np.zeros((4, 4, 4, 512, 2))
    for j, (left, right) in enumerate(d["sign"]):
        # Large constant and single-edit terms are deliberately present.
        logits[:, :, j, :, 0] = 100 + 13 * left - 20 * right
        logits[:, :, j, :, 1] = 30 + 79 * left + 5 * right
        logits[:, 0, j, :, 0] += truth * left * right
        logits[:, 1, j, :, 1] += truth * left * right
        logits[:, 3, j, :, 0] += 2 * truth * left * right
    raw = [{"logits": logits.copy(), "dot": -truth.astype(float)} for _ in range(2)]
    return d, {"vote": old}, raw


class MemoOddVerify(unittest.TestCase):
    def test_mapping_and_parity(self):
        d, x, raw = fixture()
        v = audit.decisions(d, x, raw)
        for j, k in ((1, 0), (2, 1), (3, 8), (6, 3), (7, 4), (8, 5)):
            np.testing.assert_array_equal(v[..., j], x["vote"][..., k])
        np.testing.assert_array_equal(v[0, 0, 0, :, 0], [1, -1, -1, 1])
        np.testing.assert_array_equal(v[1, 31, 5, :, 0], [-1, 1, 1, -1])
        y = audit.recount(v)
        np.testing.assert_array_equal(
            y["expected"][:, [0, 4, 5, 9, 10]], [[1, 0, 0, 0.5, 1]] * 2
        )
        audit.verify(d, x, raw, {"vote": v}, y)
        with self.assertRaises(AssertionError):
            audit.verify(d, x, raw, {"vote": -v}, y)
        with self.assertRaises(AssertionError):
            audit.verify(d, x, raw, {"vote": v}, dict(y, groups=y["groups"] + 0.01))

    def test_sign_swap_and_missing_edit(self):
        _, _, raw = fixture()
        r = raw[0]
        margins = audit._margins(r)
        for order in ([2, 3, 0, 1], [1, 0, 3, 2]):
            flipped = audit._margins(dict(r, logits=r["logits"][:, :, order]))
            np.testing.assert_array_equal(flipped[..., :4], -margins[..., :4])
        for order in ([0, 0, 2, 2], [0, 1, 0, 1]):
            absent = audit._margins(dict(r, logits=r["logits"][:, :, order]))
            np.testing.assert_array_equal(absent[..., :4], 0)

    def test_dot_gap_and_quarter_threshold(self):
        d, x, raw = fixture()
        raw[0]["logits"].fill(0)
        raw[0]["dot"].fill(0)
        raw[0]["logits"][0, 0, 0, 0, 0] = 4e-12
        raw[0]["logits"][1, 0, 3, 1, 0] = 4.1e-12
        raw[0]["dot"][0, 0] = 5e-13
        raw[0]["dot"][1, 1] = -5.1e-13
        v = audit.decisions(d, x, raw)
        np.testing.assert_array_equal(v[0, 0, 0, :, 0], [0, -1, 0, 0])
        np.testing.assert_array_equal(v[0, 0, 0, :, 5], [0, 1, 0, 0])

    def test_group_and_language_placement(self):
        d, x, raw = fixture()
        row = 16 * 14 + 8 + 2
        raw[1]["logits"][0, 0, 0, row, 0] += 16
        y = audit.recount(audit.decisions(d, x, raw))
        self.assertEqual(y["expected"][1, 0], 1 - 1 / 1024)
        self.assertEqual(y["language"][1, 1, 0], 1 - 1 / 512)
        self.assertEqual(y["groups"][1, 3, 0], 1 - 1 / 128)
        self.assertEqual(y["expected"][0, 0], 1)

    def test_reject_malformed_traces_or_prior_votes(self):
        d, x, raw = fixture()
        with self.assertRaises(AssertionError):
            audit.decisions(dict(d, sign=d["sign"][::-1]), x, raw)
        x["vote"][0, 0, 0, 0, 8] = 2
        with self.assertRaises(ValueError):
            audit.decisions(d, x, raw)
        raw[0]["dot"][0, 1] = np.nan
        with self.assertRaises(ValueError):
            audit._margins(raw[0])


if __name__ == "__main__":
    unittest.main()
