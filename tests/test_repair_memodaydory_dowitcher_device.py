"""Hand checks of DOWITCHER. No generator secret or model is used."""

import unittest
from unittest.mock import patch

import rtm_repair_memodaydory_dowitcher_device as d


def hand_bags(_, prompts):
    """Treat each whitespace-delimited word as one token."""
    rows = []
    for p in prompts:
        head, first, second, end = p.split(" | ")
        fields = {s[0]: s[2:].split() for s in (first, second)}
        rows.append((fields["A"], fields["B"], (head, first[0], second[0], end)))
    return rows


class LiftCommands(unittest.TestCase):
    def test_plain(self):
        self.assertEqual(d.command(2, 0, 0, 1), "block down / allow up")
        self.assertEqual(d.command(2, 0, 0, 1, "order"), "allow up / block down")
        self.assertEqual(d.command(1, 1, 1, 0, "word"), "내림 허용 / 올림 차단")
        with self.assertRaises(ValueError):
            d.render(0, 2, 1, 0, 1, 2, 0, 1, 0, panel="ending")

    def test_scoped(self):
        self.assertEqual(
            d.command(5, 0, 0, 0), "pick green / green is up / yellow is down"
        )
        self.assertEqual(
            d.command(5, 0, 0, 1), "avoid green / green is down / yellow is up"
        )
        self.assertEqual(
            d.command(5, 0, 0, 1, "order"), "avoid green / yellow is up / green is down"
        )
        self.assertEqual(
            d.command(4, 1, 1, 1, "word", slot=1),
            "노랑 제외 / 노랑 신호 올림 / 초록 신호 내림",
        )

    def test_holdout(self):
        train, test = d.NAMES
        self.assertTrue(set(train).isdisjoint(test))
        base, held = (
            {s for lang in panel for group in lang for s in group}
            for panel in d.ENDINGS
        )
        self.assertTrue(base.isdisjoint(held))
        self.assertEqual(len(set(d.FORMS)), 8)

    def test_flips_a_then_b(self):
        rows = [
            (2, 0, 1, 0, 2, 1, 1, 1),
            (2, 0, 0, 0, 2, 1, 1, 1),
            (5, 1, 1, 0, 1, 0, 1, 0),
            (5, 1, 1, 1, 1, 0, 1, 0),
        ]
        for name in d.PANELS:
            texts = [d.render(1, *row, panel=name) for row in rows]
            self.assertTrue(d.verify_pairs(rows, texts))
            self.assertEqual(d.swap_directions(texts[0], 0), texts[1])
            self.assertEqual(d.swap_directions(texts[2], 1), texts[3])
            texts[1] = texts[0]
            self.assertFalse(d.verify_pairs(rows, texts))

    def test_even_and_odd_error_counts(self):
        order = [5, 0, 6, 7, 3, 2, 1, 4]
        # Pair 5 holds the other command at one and c at one.
        self.assertEqual(d.mask_from_pairs(0, 1, order, 0).index(1), 5)
        self.assertEqual(d.mask_from_pairs(1, 1, order, 0).index(1), 9)
        self.assertEqual(d.mask_from_pairs(1, 1, order, 1).index(1), 13)
        for tool in (2, 7):
            for n in (1, 2, 4, 6, 10, 15):
                errors = d.mask_from_pairs(tool, n, order, 1)
                self.assertEqual(sum(errors), n)
                gap = 4 if tool % 2 else 8
                self.assertEqual(
                    sum(errors[i] != errors[i + gap] for i in range(16) if not i & gap),
                    n % 2,
                )
        with self.assertRaises(ValueError):
            d.mask_from_pairs(4, 1, [5] * 8, 0)

    @patch.object(d, "_bags", hand_bags)
    def test_bags_and_order(self):
        train = "Jack | A allow up / block down | B allow down / block up | Keep"
        familiar = "Lift | B allow down / block up | A allow up / block down | Keep"
        word = familiar.replace("up", "raise").replace("down", "lower")
        order = "Lift | B block up / allow down | A block down / allow up | Keep"
        ending = familiar.replace("Keep", "Hold")
        prompts = [train, familiar, word, order, ending]
        self.assertTrue(d._verify_blocks(None, prompts, 1))
        prompts[3] = order.replace("allow", "avoid")
        self.assertFalse(d._verify_blocks(None, prompts, 1))
        with self.assertRaises(ValueError):
            d.verify_bags(None, prompts)


if __name__ == "__main__":
    unittest.main()
