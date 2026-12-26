import unittest

import rtm_repair_memointent_data as d


class Cases(unittest.TestCase):
    def test_display(self):
        for lang in (0, 1):
            x = d.question(["first_key", "second_key"], "new_request", lang)
            y = d.question(["second_key", "first_key"], "new_request", lang)
            self.assertIn("A: first_key", x)
            self.assertEqual(
                x.replace("first_key", "X").replace("second_key", "Y"),
                y.replace("second_key", "X").replace("first_key", "Y"),
            )
            self.assertEqual(x.count("new_request"), 1)

    def test_design(self):
        x = d.report()[1]["texts"]
        self.assertEqual(x.shape, (64, 2, 4))
        for _, ko in x:
            self.assertTrue(all(any("가" <= c <= "힣" for c in s) for s in ko))
            for i in (0, 1):
                self.assertNotIn(
                    ko[3 - i], d.question(ko[:2], ko[2 + i], 1).split("요청: ")[-1]
                )
