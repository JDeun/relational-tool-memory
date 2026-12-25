"""Mocked observations and static layout checks. Never run a QUAY world."""

import unittest
from itertools import product
from unittest.mock import call, patch

import rtm_repair_memodaydory_quay_device as task


def _toy(key, purpose, count):
    if key != "toy":
        raise ValueError("Fixture expects its own key")
    draws = {
        "count/0": 4,
        "count/1": 0,
        "baseline/99": 1,
        "baseline/0": 1,
        "request-count": 3,
        "ambiguous-role": 4,
        "orientation": 1,
        "link-role/0": 1,
        "link-role/1": 0,
        "link-role/2": 1,
        "link-error/0": 1,
        "link-error/1": 0,
        "link-error/2": 3,
        "effect/0": 4,
        "effect/1": 2,
        "error/0": 0,
        "error/1": 4,
    }
    value = draws.get(purpose, 0)
    if not 0 <= value < count:
        raise ValueError("Invalid fixture range")
    return value


class QuayDevice(unittest.TestCase):
    def test_domain_and_rejection(self):
        with patch.object(task.hashlib, "sha256") as sha:
            sha.return_value.digest.side_effect = [
                b"\xff" * 32,
                (5).to_bytes(32, "big"),
            ]
            self.assertEqual(task._draw("toy", "count/1", 3), 2)
            sha.assert_called_with(b"quay-v1/toy/count/1/1")
        self.assertEqual(len(set(task.TOOLS)), 16)
        self.assertEqual(task._SPLITS, {"train": range(8), "validation": range(8, 16)})
        with patch.object(task, "_SPLITS", {"toy": range(2)}):
            self.assertEqual(
                list(task.indices("toy")), list(product(range(2), range(16)))
            )
        for args in [(-1, 0), (16, 0), (0, 16), (True, 1)]:
            with self.assertRaises(ValueError):
                task._key(*args)
        with self.assertRaises(ValueError):
            task.indices("test")

    @patch.object(task, "_key", return_value="toy")
    @patch.object(task, "_draw", side_effect=_toy)
    def test_history_is_noisy_and_independent_of_future(self, draw, unused):
        row = task.episode(22, 91)
        self.assertEqual(set(row), {"links", "old", "requests", "anchor"})
        self.assertEqual(row["links"], [[1, 0], [0, 0], [1, 0]])
        self.assertEqual(row["requests"], [1, 1, 1, 0, 0, 0])
        self.assertEqual(row["anchor"], [99, 0, 1])
        self.assertEqual(row["old"][0][0], [[0, 0, 1], [0, 1, 0]])
        self.assertEqual(
            [sum(a[2] ^ b[2] for a, b in old) for old in row["old"]], [4, 1]
        )
        for i in range(3):
            draw.assert_any_call("toy", f"link-role/{i}", 2)
            draw.assert_any_call("toy", f"link-error/{i}", 4)
        self.assertFalse(
            any(
                c.args[1].startswith(("effect/", "error/", "ambiguous"))
                for c in draw.call_args_list
            )
        )
        self.assertEqual(task._counts(0, "toy"), (4, 0))

    @patch.object(task, "_key", return_value="toy")
    @patch.object(task, "_draw", side_effect=_toy)
    def test_actions_and_labels_are_separate(self, draw, unused):
        self.assertEqual(task.probe(22, 91, 0), [[10, 0, 0], [10, 1, 0]])
        draw.assert_any_call("toy", "error/0", 5)
        self.assertFalse(
            any(
                c.args[1]
                in (
                    "effect/1",
                    "error/1",
                    "orientation",
                    "ambiguous-role",
                    "baseline/99",
                )
                for c in draw.call_args_list
            )
        )
        self.assertEqual(task.probe(22, 91, 1), [[11, 0, 0], [11, 1, 0]])
        draw.reset_mock()
        self.assertEqual(
            task.targets(22, 91), {"orientation": 1, "outcomes": [0, 1], "ambiguous": 0}
        )
        draw.assert_any_call("toy", "ambiguous-role", 8)
        self.assertFalse(
            any(c.args[1].startswith(("link-", "error/")) for c in draw.call_args_list)
        )
        for lane in [-1, 2, True]:
            with self.assertRaises(ValueError):
                task.probe(22, 91, lane)

    def test_link_errors(self):
        # Three iid fair roles and independent error draws in [0,4).
        for orientation in (0, 1):
            counts = [0] * 4
            for outcomes in product(range(4), repeat=3):
                values = [orientation, 0, outcomes[0], 1, outcomes[1], 0, outcomes[2]]
                with patch.object(task, "_draw", side_effect=values) as draw:
                    links = task._links("toy")
                self.assertEqual(draw.call_args_list[0], call("toy", "orientation", 2))
                counts[sum(r ^ k ^ orientation for r, k in links)] += 1
            self.assertEqual(counts, [27, 27, 9, 1])

    def test_static_prompt_shapes_and_toy_format(self):
        # Check dimensions and disjoint wording without materializing the panels.
        seen = set()
        for split in task._TEMPLATES.values():
            self.assertEqual(len(split), 8)
            for template in split:
                self.assertEqual(len(template), 7)
                for pair in template:
                    self.assertEqual(len(pair), 2)
                    for text in pair:
                        self.assertTrue(text.strip())
                        self.assertNotIn(text, seen)
                        seen.add(text)
        self.assertEqual(len(task.general()), 8)
        templates = tuple(
            tuple((f"en{i}", f"ko{i}") for i in range(7)) for _ in range(8)
        )
        with (
            patch.object(task, "_SPLITS", {"toy": range(8)}),
            patch.object(task, "TOOLS", [f"Tool{i}" for i in range(8)]),
            patch.object(task, "_TEMPLATES", {"toy": templates}),
        ):
            prompts = task.prompts("toy")
        self.assertEqual(len(prompts), 112)
        for i in range(8):
            for lang, tag in enumerate(("en", "ko")):
                panel = prompts[14 * i + lang : 14 * (i + 1) : 2]
                self.assertEqual(len({x for x, _, _ in panel}), 1)
                self.assertEqual(
                    [y for _, y, _ in panel], [f" {tag}{j}" for j in range(7)]
                )
                self.assertEqual({z for _, _, z in panel}, {task._TAILS[lang]})
