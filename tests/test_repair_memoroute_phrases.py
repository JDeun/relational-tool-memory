"""Check held-out instruction counterbalancing without reading any episodes."""

import re
import unittest

from rtm_repair_memoroute_phrases import TEST


class MemoRoutePhrases(unittest.TestCase):
    def test_shape_and_content(self):
        self.assertIsInstance(TEST, tuple)
        self.assertEqual(len(TEST), 4)
        unique = set()
        for style in TEST:
            self.assertIsInstance(style, tuple)
            self.assertEqual(len(style), 2)
            for language, pair in enumerate(style):
                self.assertIsInstance(pair, tuple)
                self.assertEqual(len(pair), 2)
                for text in pair:
                    self.assertTrue(text.isprintable())
                    self.assertEqual(text, text.strip())
                    self.assertEqual(bool(re.search("[가-힣]", text)), bool(language))
                    self.assertNotRegex(text, r"\b[AB]\b")
                    self.assertEqual(text.count("F"), 1)
                    self.assertEqual(text.count("S"), 1)
                    self.assertCountEqual(re.findall(r"\b[FS]\b", text), ["F", "S"])
                    unique.add(text)
        self.assertEqual(len(unique), 16)

    def test_counterbalanced_minimal_pairs(self):
        for i, style in enumerate(TEST):
            for slip, function in style:
                self.assertEqual(len(slip), len(function))
                differences = [
                    (a, b) for a, b in zip(slip, function, strict=True) if a != b
                ]
                wanted = [("S", "F"), ("F", "S")]
                self.assertEqual(differences, wanted if i < 2 else wanted[::-1])
                self.assertEqual(slip.index("S") < slip.index("F"), i < 2)
                self.assertEqual(function.index("F") < function.index("S"), i < 2)


if __name__ == "__main__":
    unittest.main()
