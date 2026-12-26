import unittest
from fractions import Fraction as F

import rtm_repair_memodaydory_futtock as f


class FuttockTests(unittest.TestCase):
    def test_unknown_is_not_xor(self):
        pairs = f.candidates("A")
        self.assertEqual(f.observe11(("OR", "Aonly")), (1, 0))
        self.assertEqual(f.identify(pairs, (1, 0)), (("OR", "Aonly"),))
        self.assertEqual(f.labels(pairs, "keep", "joint")[-1], (None, None))
        self.assertEqual(f.labels(pairs, "keep", "second"), ((0,), (0,), (1,), (None,)))

    def test_known_edit(self):
        x = f.labels(f.candidates("A"), "one", "joint")
        info, masks = f.initial(x)
        self.assertEqual(masks, (0, 0, 0, 0))
        self.assertEqual(info["pendingAnswers"], 8)
        self.assertEqual(info["support"], "")

    def test_tie_and_sharing(self):
        pair = (("OR", "A"),)
        stats, _ = f.state(pair, "keep")
        self.assertEqual(stats["joint"]["root"], "A")
        self.assertEqual(stats["joint"]["mean"], F(3, 2))
        self.assertEqual(stats["savedVsSeparate"], 1)
        self.assertEqual(f.plan(f.labels(pair, "keep", "first"))[0][0], 2)

    def test_amendment(self):
        old = f.labels((("OR", "B"),), "keep", "second")
        new = f.labels((("OR", "Bonly"),), "keep", "second")
        info, read = f.initial(old)
        self.assertEqual(info["support"], "B")
        self.assertEqual(f.amendment(read, new), (F(1, 2), 1))
        self.assertEqual(f.amendment((0,) * 4, new), (F(3, 2), 2))
