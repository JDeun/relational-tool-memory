"""Hand-written PINTAIL checks without secrets, tokenizers or device runs."""

import unittest
from unittest.mock import patch

import rtm_repair_memodaydory_pintail_device as p


def words(_, texts):
    result = []
    for text in texts:
        site, x, y, end = text.split(" | ")
        fields = {f[0]: f[2:].split() for f in (x, y)}
        result.append((fields["A"], fields["B"], (site, x[0], y[0], end)))
    return result


class Rotary(unittest.TestCase):
    def test_plain(self):
        self.assertEqual(p.command(0, 0, 0, 1), "invalid turn right / valid turn left")
        self.assertEqual(
            p.command(0, 0, 0, 1, "order"), "valid turn left / invalid turn right"
        )
        self.assertEqual(p.command(1, 1, 1, 0), "오른쪽 유효 / 왼쪽 무효")
        self.assertEqual(p.command(3, 1, 1, 0, "word"), "우측 유효 / 좌측 무효")
        with self.assertRaises(ValueError):
            p.render(0, 2, 0, 1, 1, 0, 1, 0, 1, panel="ending")

    def test_marks_then_selection(self):
        self.assertEqual(
            p.command(5, 0, 0, 0), "star points left / ring points right / follow star"
        )
        self.assertEqual(
            p.command(5, 0, 0, 1), "star points right / ring points left / avoid star"
        )
        self.assertEqual(
            p.command(5, 0, 0, 1, "order"),
            "ring points left / star points right / avoid star",
        )
        self.assertEqual(
            p.command(5, 1, 1, 1, "word", slot=1),
            "고리 방향 좌측 / 별 방향 우측 / 고리 피하기",
        )
        self.assertEqual(
            p.command(7, 1, 0, 0, order=1, background=1),
            "고리 방향 왼쪽 / 별 방향 오른쪽 / 고리 따르기",
        )

    def test_lexical_split(self):
        self.assertEqual(len({pair for group in p.NAMES for pair in group}), 16)
        self.assertEqual(
            len({w for panel in p.DIRECTIONS for pair in panel for w in pair}), 8
        )
        warm, held = p.ENDINGS
        vocab = {
            w for lang in warm for form in lang for text in form for w in text.split()
        }
        for lang in held:
            for form in lang:
                for end in form:
                    self.assertTrue(set(end.split()) - vocab, end)

    def test_minimal_pair(self):
        rows = [
            (2, 0, 0, 1, 3, 1, 1, 0),
            (2, 0, 1, 1, 3, 1, 1, 0),
            (7, 1, 1, 0, 2, 0, 1, 1),
            (7, 1, 1, 1, 2, 0, 1, 1),
        ]
        for panel in p.PANELS:
            texts = [p.render(1, *row, panel=panel) for row in rows]
            self.assertTrue(p.verify_pairs(rows, texts))
            for i in (0, 2):
                self.assertEqual(p.swap_directions(texts[i], i // 2), texts[i + 1])
                self.assertEqual(
                    sum(
                        a != b
                        for a, b in zip(
                            texts[i].split(), texts[i + 1].split(), strict=True
                        )
                    ),
                    2,
                )
            texts[1] = texts[0]
            self.assertFalse(p.verify_pairs(rows, texts))

    @patch.object(p, "_bags", words)
    def test_bags_across_panels(self):
        rows = [(1, 0, 0, 1, 3, 0, 1, 1), (6, 1, 1, 1, 0, 1, 0, 0)]
        texts = p.prompts_for(0, rows) + p.prompts_for(1, rows)
        self.assertTrue(p._verify_blocks(None, texts, 2))
        self.assertEqual(texts[0].split(" | ")[1:], texts[2].split(" | ")[1:])
        self.assertEqual(texts[2].split(" | ")[:-1], texts[8].split(" | ")[:-1])
        self.assertEqual(texts[3].split(" | ")[-1], texts[5].split(" | ")[-1])
        texts[6] = texts[6].replace("turn", "signal")
        self.assertFalse(p._verify_blocks(None, texts, 2))

    def test_paired_draws(self):
        indices = [2, 7, 6, 3, 0, 1, 5, 4]
        for tool, gap in ((0, 8), (1, 4)):
            for count in (1, 2, 4, 6, 10, 15):
                mask = p.mask_from_pairs(tool, count, indices, 1)
                self.assertEqual(sum(mask), count)
                self.assertEqual(
                    sum(mask[i] != mask[i + gap] for i in range(16) if not i & gap),
                    count % 2,
                )


if __name__ == "__main__":
    unittest.main()
