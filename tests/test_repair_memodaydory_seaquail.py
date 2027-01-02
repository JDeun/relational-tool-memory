import unittest

import rtm_repair_memodaydory_seaquail as t


class Selection(unittest.TestCase):
    def test_complete(self):
        self.assertEqual(len(t.BASES), 28)
        for a in t.BASES:
            self.assertEqual(
                len({tuple(int(i in t.SETS[v]) for v in a) for i in range(8)}), 8
            )

    def test_agree(self):
        r = t.study()
        self.assertAlmostEqual(
            r["best_log"][0]["logloss"], min(v["logloss"] for v in r["rows"])
        )
