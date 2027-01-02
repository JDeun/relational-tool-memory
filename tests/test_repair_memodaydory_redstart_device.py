"""Hand checks of REDSTART temperature commands and paired channel layouts."""

import unittest
from unittest.mock import patch

import rtm_repair_memodaydory_redstart_device as d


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


class TemperatureProtocol(unittest.TestCase):
    def test_do_skip(self):
        self.assertEqual(d.command(1, 0, 0, 0), "do lower / skip raise")
        self.assertEqual(d.command(1, 0, 0, 0, "order"), "skip raise / do lower")
        self.assertEqual(d.command(2, 1, 1, 1), "내리기 생략 / 올리기 실행")
        self.assertEqual(d.command(2, 1, 1, 1, "word"), "하강 생략 / 상승 실행")
        with self.assertRaises(ValueError):
            d.render(0, 1, 0, 0, 1, 2, 0, 0, 1, panel="order")

    def test_preset(self):
        self.assertEqual(d.command(5, 0, 1, 0), "red raise / blue lower / use red")
        self.assertEqual(d.command(5, 0, 1, 1), "red lower / blue raise / skip red")
        self.assertEqual(
            d.command(5, 0, 1, 1, "word"), "red decrease / blue increase / skip red"
        )
        self.assertEqual(
            d.command(7, 1, 0, 1, slot=1), "파랑 올리기 / 빨강 내리기 / 파랑 제외"
        )
        self.assertEqual(
            d.command(6, 1, 1, 0, "order", background=1),
            "파랑 올리기 / 빨강 내리기 / 파랑 적용",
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
                reversed_pair = d.error_masks(None, "test/", tool, count, True)
                self.assertEqual(reversed_pair["signal"], pair["shared"])
                self.assertEqual(reversed_pair["shared"], pair["signal"])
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

    @patch.object(d.t, "_shuffle", lambda key, path, xs: list(xs))
    def test_history_regimes(self):
        # Three errors at the end for role 0, ten at the end for role 1.
        pairs = [
            [r, r ^ int(i >= (13 if r == 0 else 6))] for i in range(16) for r in (0, 1)
        ]
        for nested in (False, True):
            history = d.triples(None, 1, 0, pairs, nested)
            self.assertEqual([[r, s] for r, p, s in history], pairs)
            overlap = []
            for role in (0, 1):
                sample = [(p != r, s != r) for r, p, s in history if r == role]
                self.assertEqual(len(sample), 16)
                self.assertEqual(sum(a for a, b in sample), 6)
                overlap.append(sum(a and b for a, b in sample))
            self.assertEqual(overlap, [3, 6] if nested else [0, 0])
        with self.assertRaises(ValueError):
            d.triples(None, 0, 0, [[0, 1]] * 32, False)

    @patch.object(d.t, "_shuffle", lambda key, path, xs: list(reversed(list(xs))))
    def test_balanced_by_mode_rate_and_drift(self):
        modes = [
            [[r, s, w, c] for r in (0, 1)]
            for s in (0, 1)
            for w in (0, 1)
            for c in (0, 1)
        ]
        nesting = d.regimes(None, modes)
        rates = d.assign(modes, (10, 1, 15, 6))
        self.assertTrue(all(sum(x) == 1 for x in nesting))
        for m in (0, 1):
            for e in (1, 6, 10, 15):
                self.assertEqual(
                    sorted(nesting[j][m] for j in range(8) if rates[j][m] == e),
                    [False, True],
                )
            for weak in (0, 1):
                self.assertEqual(
                    sum(nesting[j][m] for j in range(8) if modes[j][m][2] == weak), 2
                )


if __name__ == "__main__":
    unittest.main()
