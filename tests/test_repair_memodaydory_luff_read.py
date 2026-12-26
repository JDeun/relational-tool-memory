"""Small, hand-built LUFF fixtures without a tokenizer, model or live device."""

import copy
import unittest

import numpy as np
import rtm_repair_memodaydory_luff_read as read
import torch


def _trial(changed):
    # Before, only A matters. After, the baseline also changes in both cases.
    return [[0, 1, 0], [1, 1, 0] if changed else [1, 0, 1]]


def _history():
    # Truth tables are in 00, 01, 10, 11 order. X controls the first tool,
    # inverted Y the second, with one misleading block on the second tool.
    x = [0, 0, 1, 1]
    y = [0, 1, 0, 1]
    inverted = [1, 0, 1, 0]
    return {
        "slots": [[0, 0], [0, 1], [1, 0]],
        "calibration": [
            [[_trial(bit) for bit in block] for block in blocks]
            for blocks in ((x, x, x), (inverted, y, inverted))
        ],
    }


class LuffRead(unittest.TestCase):
    def test_select_is_per_tool_and_independent_of_front(self):
        history = _history()
        role, m = read.select(history)
        self.assertIsInstance(role, np.ndarray)
        self.assertIsInstance(m, np.ndarray)
        self.assertEqual(role.shape, (2,))
        self.assertEqual(m.shape, (2,))
        np.testing.assert_array_equal(role, [0, 1])
        self.assertGreater(m[0], 0)
        self.assertLess(m[1], 0)
        self.assertGreater(abs(m[0]), abs(m[1]))
        history["slots"] = [[1, 1], [1, 0], [0, 1], [0, 0]]
        moved_role, moved_m = read.select(history)
        np.testing.assert_array_equal(moved_role, role)
        np.testing.assert_array_equal(moved_m, m)

    def test_reversal_changes_only_one_tool_polarity(self):
        for tool in (0, 1):
            history = _history()
            original = copy.deepcopy(history)
            role, m = read.select(history)
            changed = read.reverse(history, tool)
            self.assertEqual(history, original)
            self.assertEqual(changed["slots"], original["slots"])
            for t, blocks in enumerate(original["calibration"]):
                for b, block in enumerate(blocks):
                    for j, (before, after) in enumerate(block):
                        b0, a0 = changed["calibration"][t][b][j]
                        self.assertEqual(b0, before)
                        expected = (
                            [after[0], after[2], after[1]] if t == tool else after
                        )
                        self.assertEqual(a0, expected)
            flipped_role, flipped_m = read.select(changed)
            np.testing.assert_array_equal(flipped_role, role)
            expected_m = m.copy()
            expected_m[tool] *= -1
            np.testing.assert_allclose(flipped_m, expected_m)
            self.assertEqual(read.reverse(changed, tool), original)
            changed["slots"][0][0] = 99
            changed["calibration"][1 - tool][0][0][0][0] = 99
            self.assertEqual(history, original)

    def test_isolated_pieces_are_order_independent(self):
        prompts = [
            ["Toy X.", " A:", " alpha", " B:", " beta"],
            ["Toy X.", " B:", " gamma", " A:", " alpha"],
            ["Toy Y.", " A:", " alpha", " B:", " beta"],
        ]
        pieces, lookup = read.isolate(prompts, _history())
        self.assertIsInstance(pieces, list)
        self.assertEqual(len(set(pieces)), 5)
        self.assertEqual(len(pieces), 5)
        self.assertIsInstance(lookup, np.ndarray)
        self.assertEqual(lookup.dtype, np.int64)
        self.assertEqual(lookup.shape, (3, 2))
        for (marker, h0, p0, h1, p1), (left, right) in zip(
            prompts, lookup, strict=True
        ):
            self.assertEqual(pieces[left], (marker, h0, p0))
            self.assertEqual(pieces[right], (marker, h1, p1))
        self.assertEqual(lookup[0, 0], lookup[1, 1])
        self.assertNotEqual(lookup[0, 0], lookup[2, 0])
        changed = copy.deepcopy(prompts)
        changed[0][4] = " new other predicate"
        other, indices = read.isolate(changed, _history())
        self.assertEqual(other[indices[0, 0]], pieces[lookup[0, 0]])

    def test_signed_write_preserves_endpoint_and_padding(self):
        x = torch.tensor(
            [
                [1.0, 0.0, 1.0],
                [2.0, 1.0, 0.0],
                [3.0, -1.0, 1.0],
                [4.0, 0.0, 2.0],
                [5.0, 1.0, 2.0],
            ]
        ).repeat(2, 1, 1)
        original = x.clone()
        ends = [3, 5]
        m = np.array([0.75, -0.75], dtype=np.float32)
        k = torch.tensor([1.0, 0.0, 0.0])
        v = torch.tensor([0.0, 1.0, 0.0])
        delta = read.write(x, ends, m, k, v)
        self.assertTrue(torch.equal(x, original))
        self.assertEqual(delta.shape, x.shape)
        self.assertEqual(delta.dtype, x.dtype)
        self.assertTrue(torch.isfinite(delta).all())
        for i, end in enumerate(ends):
            self.assertTrue(delta[i, : end - 1].abs().sum() > 0)
            self.assertTrue(
                torch.equal((x + delta)[i, end - 1 :], original[i, end - 1 :])
            )
            self.assertEqual(torch.count_nonzero(delta[i, end - 1 :]).item(), 0)
            solo = read.write(x[i : i + 1], [end], m[i : i + 1], k, v)
            torch.testing.assert_close(solo[0], delta[i])
        torch.testing.assert_close(delta[0, :2], -delta[1, :2])
        torch.testing.assert_close(read.write(x, ends, -m, k, v), -delta)
        torch.testing.assert_close(
            read.write(x, ends, np.zeros_like(m), k, v), torch.zeros_like(x)
        )

    def test_two_localized_markers_per_owner(self):
        prompts, slots = [], []
        for tool in range(8):
            for lang in "xy":
                for word in range(8):
                    for _ in range(4):
                        prompts.append(
                            [f"{lang}{tool}", "a", str(word), "b", str(word)]
                        )
                        slots.append([tool, 0])
        history = {"slots": slots, "calibration": _history()["calibration"] * 4}
        pieces = read.arrange(prompts, history)[0]
        self.assertEqual(len(pieces), 256)
        for row in prompts:
            if row[0] == "x1":
                row[0] = "x0"
                row[2] += "other"
                row[4] += "other"
        with self.assertRaisesRegex(ValueError, "markers"):
            read.arrange(prompts, history)
