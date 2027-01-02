"""Independent handwritten examples for exact SHELDUCK arithmetic."""

import unittest
from collections import Counter

import rtm_repair_memodaydory_shelduck as s


class Checks(unittest.TestCase):
    def test_bilingual_binding(self):
        en = "follow red where blue means left and red means right"
        ko = "빨강 경로 제외 / 파랑 경로 왼쪽 / 빨강 경로 오른쪽"
        self.assertEqual(s.command("en", 0, 0, 1, 0), en)
        self.assertEqual(s.command("ko", 1, 0, 1, 0), ko)
        self.assertEqual(s.parse("en", en), 1)
        self.assertEqual(s.parse("ko", ko), -1)
        self.assertEqual(s.parse("en", en.replace("follow", "skip")), -1)
        self.assertEqual(s.parse("ko", ko.replace("제외", "선택")), 1)

    def test_unknown_and_ngrams(self):
        v = s.features("a b a b", 3)
        self.assertEqual(v[("a", "b")], 2)
        self.assertEqual(v[("b", "a", "b")], 1)
        self.assertEqual(sum(v.values()), 9)
        a = s.features("a x b y", 3, {"a", "b"})
        b = s.features("a y b x", 3, {"a", "b"})
        self.assertEqual(a, b)
        c = s.collisions([a, b, v], [1, -1, 1])
        self.assertEqual((c["groups"], c["mixed"], c["best"]), (2, 1, 2))

    def test_no_rounding(self):
        n = 10**20
        self.assertEqual(s.rank([[n, n + 1], [n + 1, n + 2]]), 2)
        self.assertEqual(s.rank([[n, n + 1], [2 * n, 2 * n + 2]]), 1)

    def test_xor_monomials(self):
        x = [Counter(), Counter(a=1), Counter(b=1), Counter(a=1, b=1)]
        y = [1, -1, -1, 1]
        self.assertEqual(s.moments(x, y, 2), [(0, 0), (0, 0), (1, 2)])
        linear, quad = s.polynomial(x, y, 2)
        self.assertTrue(linear["orthogonal"])
        self.assertEqual((linear["rank"], linear["augmentedRank"]), (3, 4))
        self.assertTrue(quad["exact"])
        self.assertEqual(quad["targetKernelTarget"], 2)

    def test_regression_failure_need_not_preclude_signs(self):
        x = [Counter(), Counter(a=1), Counter(a=2)]
        y = [-1, 1, 1]
        linear, quad = s.polynomial(x, y, 2)
        self.assertFalse(linear["orthogonal"])
        self.assertFalse(linear["exact"])
        self.assertTrue(quad["exact"])
        self.assertEqual([1 if v["a"] > 0 else -1 for v in x], y)


if __name__ == "__main__":
    unittest.main()
