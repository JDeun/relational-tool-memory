"""Hand checks of SKYLARK protocol. No seeds or device histories."""

import unittest
from unittest.mock import patch

import rtm_repair_memodaydory_skylark_device as s


def words(_, texts):
    for text in texts:
        site, first, second, end = text.split(" | ")
        fields = {x[0]: x[2:].split() for x in (first, second)}
        yield fields["A"], fields["B"], (site, first[0], second[0], end)


def hand_bags(_, texts):
    return list(words(_, texts))


def hand_noise(_, path, tool, count):
    order = {
        "case/0": [2, 1, 7, 4, 3, 0, 5, 6],
        "case/1": [6, 5, 0, 3, 4, 7, 1, 2],
        "case/2": [0, 1, 2, 3, 4, 5, 6, 7],
        "case/3": [7, 6, 5, 4, 3, 2, 1, 0],
    }[path]
    return s.mask_from_pairs(tool, count, order, tool % 2)


class Lighting(unittest.TestCase):
    def test_accept_reject(self):
        self.assertEqual(s.command(0, 0, 1, 0), "accept on / reject off")
        self.assertEqual(s.command(2, 0, 1, 0, "order"), "reject off / accept on")
        self.assertEqual(s.command(3, 1, 0, 1), "켜짐 기각 / 꺼짐 채택")
        self.assertEqual(s.command(3, 1, 0, 1, "word"), "점등 기각 / 소등 채택")
        with self.assertRaises(ValueError):
            s.render(0, 1, 1, 0, 0, 1, 1, 0, 0, panel="word")

    def test_choose_mark(self):
        self.assertEqual(
            s.command(5, 0, 0, 1), "square shows on / circle shows off / exclude square"
        )
        self.assertEqual(
            s.command(6, 0, 1, 1, "order"),
            "circle shows on / square shows off / exclude square",
        )
        self.assertEqual(
            s.command(4, 0, 1, 0, "word"),
            "square shows lit / circle shows dark / select square",
        )
        self.assertEqual(
            s.command(7, 1, 1, 0, slot=1),
            "동그라미 표시 켜짐 / 네모 표시 꺼짐 / 동그라미 선택",
        )
        self.assertEqual(
            s.command(6, 1, 0, 1, "word", slot=1),
            "동그라미 표시 점등 / 네모 표시 소등 / 동그라미 배제",
        )

    def test_word_boundaries(self):
        self.assertEqual(len({pair for split in s.NAMES for pair in split}), 16)
        self.assertEqual(
            len({word for panel in s.DIRECTIONS for pair in panel for word in pair}), 8
        )
        familiar, held = s.ENDINGS
        seen = {
            word
            for lang in familiar
            for style in lang
            for line in style
            for word in line.split()
        }
        for lang in held:
            for style in lang:
                for line in style:
                    self.assertTrue(set(line.split()) - seen, line)

    @patch.object(s, "_bags", hand_bags)
    def test_matching_and_order(self):
        rows = [
            (2, 0, 1, 0, 1, 1, 0, 1),
            (2, 0, 0, 0, 1, 1, 0, 1),
            (5, 1, 0, 0, 3, 0, 1, 0),
            (5, 1, 0, 1, 3, 0, 1, 0),
        ]
        train = s.prompts_for(0, rows)
        held = s.prompts_for(1, rows)
        self.assertTrue(s._verify_blocks(None, train + held, 4))
        for i in range(0, 16, 4):
            self.assertTrue(s.verify_pairs(rows, held[i : i + 4]))
            for j in (i, i + 2):
                self.assertEqual(
                    sum(
                        x != y
                        for x, y in zip(
                            held[j].split(), held[j + 1].split(), strict=True
                        )
                    ),
                    2,
                )
        self.assertEqual(held[0].split(" | ")[:-1], held[12].split(" | ")[:-1])
        held[8] = held[8].replace("accept", "refuse")
        self.assertFalse(s._verify_blocks(None, train + held, 4))

    @patch.object(s, "noise", hand_noise)
    def test_nested_order_and_minimal_pairs(self):
        for tool, gap in ((2, 8), (7, 4)):
            for count in (1, 6, 10, 15):
                pair = s.error_masks(None, "case/", tool, count)
                passive, source, a, b = zip(*pair["signal"], strict=True)
                other, nested, other_a, other_b = zip(*pair["shared"], strict=True)
                self.assertEqual((passive, a, b), (other, other_a, other_b))
                self.assertEqual(
                    (sum(passive), sum(source), sum(nested), sum(a), sum(b)),
                    (6, count, count, 2, 2),
                )
                self.assertEqual(
                    sum(x * y for x, y in zip(passive, nested, strict=True)),
                    min(6, count),
                )
                self.assertLess(
                    sum(x * y for x, y in zip(passive, source, strict=True)),
                    min(6, count),
                )
                for mask in (source, nested, passive, a, b):
                    self.assertEqual(
                        sum(
                            mask[i] != mask[i + gap] for i in range(16) if not (i & gap)
                        ),
                        sum(mask) % 2,
                    )


if __name__ == "__main__":
    unittest.main()
