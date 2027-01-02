"""Hand-written EIDER examples. No device seeds, histories, or study runs."""

import re
import unittest
from types import SimpleNamespace

import rtm_repair_memodaydory_eider_device as d


class ExampleTokenizer:
    def __init__(self, positional=False):
        self.vocab = {}
        self.positional = positional

    def encode(self, text, *, add_special_tokens):
        if add_special_tokens:
            raise AssertionError("expected bare text")
        ids, offsets = [], []
        for i, match in enumerate(re.finditer(r" ?\S+", text)):
            key = (match.group(), i if self.positional else 0)
            ids.append(self.vocab.setdefault(key, len(self.vocab) + 2))
            offsets.append(match.span())
        return SimpleNamespace(ids=ids, offsets=offsets)


class Grammar(unittest.TestCase):
    def test_controls(self):
        self.assertEqual(d.command(1, 0, 0, 1), "skip right and use left")
        self.assertEqual(d.command(1, 0, 0, 1, "order"), "use left and skip right")
        self.assertEqual(d.command(2, 1, 1, 0, "word"), "우현 선택 그리고 좌현 제외")
        with self.assertRaises(ValueError):
            d.render(0, 4, 0, 0, 1, 2, 1, 0, 1, panel="order")

    def test_meaning_uses_selected_color_not_first_direction(self):
        self.assertEqual(
            d.command(4, 0, 0, 0),
            "follow red where red means left and blue means right",
        )
        self.assertEqual(
            d.command(4, 0, 0, 1), "skip red where red means right and blue means left"
        )
        self.assertEqual(
            d.command(4, 0, 0, 1, "order"),
            "skip red where blue means left and red means right",
        )
        self.assertEqual(
            d.command(5, 1, 1, 1, slot=1),
            "파랑 경로 제외 / 파랑 경로 왼쪽 / 빨강 경로 오른쪽",
        )
        self.assertEqual(
            d.command(5, 1, 1, 0, "word", background=1),
            "파랑 경로 선택 / 빨강 경로 좌현 / 파랑 경로 우현",
        )

    def test_swaps_physical_role_not_field_index(self):
        prompt = "left | B skip right and use left | A use left and skip right | right"
        swapped = "left | B skip right and use left | A use right and skip left | right"
        self.assertEqual(d.swap_directions(prompt, 0), swapped)
        self.assertEqual(d.swap_directions(swapped, 0), prompt)
        with self.assertRaises(ValueError):
            d.swap_directions(prompt, 2)
        with self.assertRaises(ValueError):
            d.swap_directions(prompt.replace("skip right", "skip left"), 1)

    def test_four_panels(self):
        for tool, ko in ((2, 0), (6, 1)):

            def panel(a, b, tool=tool, ko=ko):
                return d.prompts_for(1, [(tool, ko, a, b, 2, 1, 0, 1)])

            familiar, word, order, ending = original = panel(0, 1)
            self.assertEqual([d.swap_directions(p, 0) for p in original], panel(1, 1))
            self.assertEqual([d.swap_directions(p, 1) for p in original], panel(0, 0))
            self.assertEqual(ending.rsplit(" | ", 1)[0], familiar.rsplit(" | ", 1)[0])
            self.assertNotEqual(ending, familiar)
            self.assertNotEqual(order, familiar)
            self.assertCountEqual(order.split(), familiar.split())
            self.assertEqual(word.split(" | ")[-1], familiar.split(" | ")[-1])
            self.assertNotEqual(word, familiar)

    def test_token_audit(self):
        train = "Boat | A use left and skip right | B use right and skip left | Go"
        familiar = "Ship | B use right and skip left | A skip left and use right | Stop"
        word = familiar.replace("right", "starboard").replace("left", "port")
        order = "Ship | B skip left and use right | A use right and skip left | Stop"
        ending = familiar.replace("Stop", "End")
        texts = [train, familiar, word, order, ending]
        self.assertTrue(d._verify_blocks(ExampleTokenizer(), texts, 1))
        self.assertFalse(d._verify_blocks(ExampleTokenizer(True), texts, 1))
        texts[3] = order.replace("skip", "ignore")
        self.assertFalse(d._verify_blocks(ExampleTokenizer(), texts, 1))
        with self.assertRaises(ValueError):
            d.verify_bags(ExampleTokenizer(), texts)


if __name__ == "__main__":
    unittest.main()
