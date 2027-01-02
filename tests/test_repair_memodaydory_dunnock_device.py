"""Hand checks of DUNNOCK valve commands and paired channel layouts."""

import unittest
from unittest.mock import patch

import rtm_repair_memodaydory_dunnock_device as d


def hand_bags(_, texts):
    result = []
    for text in texts:
        site, x, y, end = text.split(" | ")
        fields = {f[0]: f[2:].split() for f in (x, y)}
        result.append((fields["A"], fields["B"], (site, x[0], y[0], end)))
    return result


def hand_noise(_, path, tool, n):
    keys = {"test/0": 0, "test/1": 3, "test/2": 1, "test/3": 2}
    order = [(i + keys[path]) % 8 for i in range(8)]
    return d.mask_from_pairs(tool, n, order, 1)


class ValveProtocol(unittest.TestCase):
    def test_do_skip(self):
        self.assertEqual(d.command(1, 0, 0, 0), "do close / skip open")
        self.assertEqual(d.command(1, 0, 0, 0, "order"), "skip open / do close")
        self.assertEqual(d.command(2, 1, 1, 1), "닫기 생략 / 열기 실행")
        self.assertEqual(d.command(2, 1, 1, 1, "word"), "폐쇄 생략 / 개방 실행")
        with self.assertRaises(ValueError):
            d.render(0, 1, 0, 0, 1, 2, 0, 0, 1, panel="order")

    def test_schedule(self):
        self.assertEqual(d.command(5, 0, 1, 0), "day open / night close / use day")
        self.assertEqual(d.command(5, 0, 1, 1), "day close / night open / skip day")
        self.assertEqual(
            d.command(5, 0, 1, 1, "word"), "day seal / night unseal / skip day"
        )
        self.assertEqual(
            d.command(7, 1, 0, 1, slot=1), "야간 열기 / 주간 닫기 / 야간 제외"
        )
        self.assertEqual(
            d.command(6, 1, 1, 0, "order", background=1),
            "야간 열기 / 주간 닫기 / 야간 적용",
        )

    def test_seen_and_unseen_words(self):
        self.assertEqual(len({name for split in d.NAMES for name in split}), 16)
        self.assertEqual(
            len({w for panel in d.DIRECTIONS for lang in panel for w in lang}), 8
        )
        known, held = d.ENDINGS
        vocab = {
            word
            for language in known
            for group in language
            for text in group
            for word in text.split()
        }
        for language in held:
            for group in language:
                for text in group:
                    self.assertTrue(set(text.split()) - vocab, text)

    @patch.object(d, "_bags", hand_bags)
    def test_physical_role_and_matching(self):
        rows = [
            (0, 1, 0, 1, 0, 1, 0, 0),
            (0, 1, 1, 1, 0, 1, 0, 0),
            (5, 0, 1, 0, 2, 0, 1, 1),
            (5, 0, 1, 1, 2, 0, 1, 1),
        ]
        train = d.prompts_for(0, rows)
        panels = d.prompts_for(1, rows)
        self.assertTrue(d._verify_blocks(None, train + panels, 4))
        self.assertEqual(panels[0].split(" | ")[1][0], "B")
        self.assertEqual(panels[2].split(" | ")[1][0], "A")
        for start in range(0, 16, 4):
            self.assertTrue(d.verify_pairs(rows, panels[start : start + 4]))
            for j in (start, start + 2):
                self.assertEqual(
                    sum(
                        x != y
                        for x, y in zip(
                            panels[j].split(), panels[j + 1].split(), strict=True
                        )
                    ),
                    2,
                )
        self.assertEqual(panels[2].split(" | ")[:-1], panels[14].split(" | ")[:-1])
        self.assertEqual(panels[0].split(" | ")[-1], train[0].split(" | ")[-1])
        panels[8] = panels[8].replace("실행", "적용")
        self.assertFalse(d._verify_blocks(None, train + panels, 4))

    @patch.object(d, "noise", hand_noise)
    def test_paired_error_layout(self):
        for tool, gap in ((4, 8), (1, 4)):
            for count in (1, 6, 10, 15):
                pair = d.error_masks(None, "test/", tool, count)
                passive, source, a, b = zip(*pair["signal"], strict=True)
                other, nested, c, f = zip(*pair["shared"], strict=True)
                self.assertEqual((passive, a, b), (other, c, f))
                self.assertEqual(
                    tuple(map(sum, (passive, source, nested, a, b))),
                    (6, count, count, 2, 2),
                )
                self.assertEqual(
                    sum(x * y for x, y in zip(passive, nested, strict=True)),
                    min(6, count),
                )
                for mask in (passive, source, nested, a, b):
                    self.assertEqual(
                        sum(mask[i] != mask[i + gap] for i in range(16) if not i & gap),
                        sum(mask) % 2,
                    )


if __name__ == "__main__":
    unittest.main()
