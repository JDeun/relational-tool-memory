import unittest

import numpy as np
import rtm_repair_memofield_run as r


class Tokens(unittest.TestCase):
    def test_padding(self):
        a = r.unpad(
            {"queryTokens": np.array([[1, 2, -1], [3, 4, 5]]), "queryLength": [2, 3]}
        )
        self.assertEqual(a, [[1, 2], [3, 4, 5]])

    def test_only_text(self):
        texts = np.array([["key0", "key1", "intent0", "intent1"]] * 128).reshape(
            64, 2, 4
        )
        bank, questions = r.original.prompts(texts)
        self.assertEqual(len(bank), len(questions))
        for i, q in enumerate(questions):
            self.assertIn("intent" + str(i // 2 % 2), q)
            self.assertNotIn("intent" + str(1 - i // 2 % 2), q)
