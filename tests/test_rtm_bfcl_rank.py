import math
import unittest
from itertools import permutations

from rtm_bfcl_rank import rank


class TestLexicalRank(unittest.TestCase):
    def test_bm25_and_field(self):
        candidates = [("Sky", "sky", ""), ("", "", "sea")]
        scores = rank("sky SKY", candidates)
        self.assertEqual(scores["bm25"], rank("sky", candidates)["bm25"])
        # tf=2, df=1, N=2, length=2, mean=1.5.
        self.assertAlmostEqual(scores["bm25"][0], math.log(2) * 4.4 / 3.5)
        self.assertEqual(scores["bm25"][1], 0)
        self.assertAlmostEqual(scores["field"][0], 3 * math.log(2))
        self.assertEqual(scores["field"][1], 0)

    def test_field_weight_and_visibility(self):
        candidates = [("x x", "", ""), ("", "x", ""), ("", "", "x"), ("", "", "")]
        value = math.log1p(1.5 / 3.5)
        scores = rank("x", candidates)
        self.assertEqual(scores["field"], [2 * value, value, value, 0.0])
        self.assertEqual(scores["char"], [1.0, 1.0, 1.0, 0.0])

    def test_char_inflections_and_repetitions(self):
        candidates = [("reader", "", ""), ("read", "", "")]
        scores = rank("read", candidates)
        self.assertAlmostEqual(scores["char"][0], 3 / math.sqrt(4 * 6))
        self.assertEqual(scores["bm25"][0], 0)
        self.assertEqual(scores["field"][0], 0)
        self.assertEqual(scores["char"][1], 1)
        self.assertAlmostEqual(
            rank("x x y", [("x", "", "")])["char"][0], 2 / math.sqrt(5)
        )

    def test_token_boundaries(self):
        a = ("getHTTPStatus2Code_한글", "Ｓｔｒａße", "")
        b = ("get http status2 code 한글", "strasse", "")
        for scores in rank("GET status2 HTTP code 한글 strasse", [a, b]).values():
            self.assertEqual(scores[0], scores[1])
            self.assertGreater(scores[0], 0)

    def test_empty(self):
        self.assertEqual(rank("", []), {"bm25": [], "field": [], "char": []})
        for q, candidates in [
            ("", [("a", "", "b")] * 2),
            ("find", [("", "", "")] * 2),
        ]:
            for scores in rank(q, candidates).values():
                self.assertEqual(scores, [0.0, 0.0])

    def test_permutations_preserve_scores_and_ties(self):
        a = ("draw", "blue circle", "radius")
        candidates = [a, ("paint", "blue", "width"), ("", "draw", ""), a]
        q = "draw blue circles of radius two"
        expected = rank(q, candidates)
        for p in permutations(range(4)):
            trial = rank(q, [candidates[i] for i in p])
            for k, scores in expected.items():
                self.assertEqual(trial[k], [scores[i] for i in p])
