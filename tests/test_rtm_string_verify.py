import itertools
import unittest

from rtm_string_choice import predict
from rtm_string_search import likelihood
from rtm_string_verify import cap, compare, delta, reconstruct


class Verify(unittest.TestCase):
    def test_mass_bound(self):
        a = ("a", "b")
        b = ("b", "a")
        self.assertTrue(cap([a, b], [0, -6.1], a)["forced"])
        self.assertFalse(cap([a, b], [0, -6.1], b)["possible"])
        self.assertTrue(cap([a, b, b], [0, -6.1, -6.1], b)["possible"])
        self.assertFalse(cap([a, b], [0, -1], ("c", "d"))["present"])

    def test_pairwise_perturbations(self):
        rows = [("a", "a"), ("a", "b"), ("a", "b")]
        for scores in itertools.product([0, -1, -6, -8, -83], repeat=3):
            for change in itertools.product([-3.0, 0.0, 3.0], repeat=3):
                s = [x + y for x, y in zip(scores, change, strict=True)]
                pair = predict(rows, likelihood(s))
                upper = cap(rows, scores, pair)
                self.assertTrue(upper["possible"])
                if upper["forced"]:
                    self.assertEqual(tuple(upper["best"]), pair)

    def test_exact(self):
        self.assertEqual(compare(("Ab", "ab"), ("ab", "ab")), [False, True, False])
        self.assertEqual(delta([1, 1, 0], [0, 0, 1])["worst"], 0)

    def test_split(self):
        rows = [[["input" + str(i)], "hello"] for i in range(7)]
        seen, wrong, truth, queries, y = reconstruct(
            7, {"support": rows[:2], "test": rows[2:]}
        )
        self.assertEqual(len(seen), 7)
        self.assertEqual(len(queries), 3)
        self.assertEqual(len(y), 2)
        self.assertEqual(sum(x != z for x, z in zip(wrong, truth, strict=True)), 1)
