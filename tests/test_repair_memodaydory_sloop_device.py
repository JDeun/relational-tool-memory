"""Toy SLOOP checks. Never construct an experimental split."""

import unittest
from collections import Counter, defaultdict
from itertools import product
from unittest.mock import patch

import rtm_repair_memodaydory_sloop_device as device

_TOY_FRAME = (("keep", "flip"), ("!keep", "!flip"), "redo")
_TOY_ROWS = ((0, 0, 0, 0), (1, 0, 0, 1), (0, 1, 1, 0), (1, 1, 1, 1))


def _change(pair):
    before, after = pair
    return before[0] ^ before[1] ^ after[0] ^ after[1]


class SloopDevice(unittest.TestCase):
    def test_split_schema(self):
        self.assertEqual(len(set(device._NAMES[True] + device._NAMES[False])), 16)
        self.assertEqual(device._SITUATIONS, tuple(product((0, 1), repeat=4)))
        for ko in (0, 1):
            self.assertNotEqual(device._FRAMES[True][ko], device._FRAMES[False][ko])
        with self.assertRaises(ValueError):
            device.build(b"short", False, False)
        with self.assertRaises(ValueError):
            device.build(b"x" * 32, False, 1)
        with self.assertRaises(ValueError):
            device.build(b"x" * 32, 0, True)

    def test_toy_clause_order_and_negation(self):
        for value, negative, correction in product((0, 1), repeat=3):
            text = device._predicate(_TOY_FRAME, value, negative, correction)
            prefix = "!" if negative else ""
            expected = prefix + ("flip" if value != negative else "keep")
            other = prefix + ("keep" if value != negative else "flip")
            self.assertEqual(
                text, " " + (other + " redo " if correction else "") + expected
            )
        example = device._render("Toy", _TOY_FRAME, 1, (1, 0, 1, 1), 1, 0)
        self.assertEqual(
            example,
            ["Tool Toy.", " B:", " !flip redo !keep", " A:", " !keep redo !flip"],
        )

    def test_toy_device_and_rejection(self):
        for shared, baseline in product((0, 1), repeat=2):
            self.assertEqual(
                device._observe(shared, baseline),
                [baseline, baseline ^ shared, baseline ^ (1 - shared)],
            )
        with patch.object(
            device.hmac, "digest", side_effect=[b"\xff\xff", b"\x00\x07"]
        ) as digest:
            self.assertEqual(device._draw(b"toy", "fixture", 6), 1)
            self.assertEqual(digest.call_count, 2)

    def test_tiny_fixture_has_no_unlabeled_calls(self):
        names = {True: ("ToyX", "ToyY"), False: ("ToyJ", "ToyK")}
        frames = dict.fromkeys((True, False), (_TOY_FRAME, _TOY_FRAME))
        with (
            patch.object(device, "_NAMES", names),
            patch.object(device, "_FRAMES", frames),
            patch.object(device, "_SITUATIONS", _TOY_ROWS),
        ):
            for split in (False, True):
                self._check_tiny_fixture(split)

    def _check_tiny_fixture(self, split):
        seed = b"t" * 32
        with (
            patch.object(
                device, "_current", side_effect=AssertionError("unsealed live calls")
            ),
            patch.object(
                device, "_transition", wraps=device._transition
            ) as measurements,
        ):
            prompts, history, hidden = device.build(seed, split, False)
            self.assertIsNone(hidden)
            self.assertEqual(measurements.call_count, 2 * 2 * 3)
            self.assertTrue(
                all(
                    m.args[1].startswith("calibration/")
                    for m in measurements.call_args_list
                )
            )
        self.assertEqual(set(history), {"slots", "calibration"})
        with patch.object(
            device, "_transition", wraps=device._transition
        ) as measurements:
            visible, observed, targets = device.build(seed, split, True)
            self.assertEqual(measurements.call_count, 2 * (2 * 3 + len(_TOY_ROWS)))
        self.assertEqual((prompts, history), (visible, observed))
        self.assertEqual(len(prompts), 2 * len(_TOY_ROWS) * 4)
        self.assertEqual(set(targets), {"calls", "meta"})
        source = []
        for trials in history["calibration"]:
            counts = [sum(map(_change, slot)) for slot in trials]
            self.assertIn(sorted(counts), ([0, 2], [1, 3]))
            source.append(int(counts[1] > counts[0]))
        self.assertEqual(sorted(source), [0, 1])
        seen = defaultdict(list)
        for segments, slots, pair, meta in zip(
            prompts, history["slots"], targets["calls"], targets["meta"], strict=True
        ):
            tool, change, display, negative, correction, front, ko = meta
            self.assertEqual(slots, [tool, front])
            self.assertEqual(
                segments[1::2], [" B:", " A:"] if front else [" A:", " B:"]
            )
            self.assertEqual(len(segments), 5)
            for slot, clause in zip((front, 1 - front), segments[2::2], strict=True):
                value = change if slot == source[tool] else display
                self.assertEqual(
                    clause, device._predicate(_TOY_FRAME, value, negative, correction)
                )
            seen[tuple(meta[:5])].append((front, ko, pair))
        self.assertEqual(len(seen), 2 * len(_TOY_ROWS))
        errors = Counter()
        for (tool, change, *_), group in seen.items():
            self.assertEqual(
                sorted((f, k) for f, k, _ in group), list(product((0, 1), repeat=2))
            )
            first = group[0][2]
            self.assertTrue(all(pair == first for _, _, pair in group))
            self.assertEqual(len({id(pair[0]) for _, _, pair in group}), 4)
            errors[tool] += int(_change(first) != change)
        self.assertEqual(errors, {0: 2, 1: 2})
