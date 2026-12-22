import unittest
from types import SimpleNamespace

import numpy as np
import rtm_repair_memoroute_run as m


class PromptTest(unittest.TestCase):
    def test_source_order(self):
        def encode(t, add_special_tokens):
            return SimpleNamespace(
                input_ids=([1] if add_special_tokens else []) + list(map(ord, t))
            )

        x = np.array(
            [
                [
                    ["(11,)", "secret", "history"],
                    ["(22,)", "past", "old"],
                    ["(33,)", "3", "9"],
                ]
            ]
            * 32
        )
        for phrases in m.src.phrases():
            rows = m.prompts(encode, x, phrases)
            self.assertEqual(len(rows), 2048)
            for row in rows[:8]:
                text = "".join(map(chr, row[1:]))
                self.assertIn("(33,)", text)
                self.assertNotIn("secret", text)
                self.assertNotIn("past", text)
            self.assertNotEqual(rows[0], rows[2])
            self.assertEqual(sorted(rows[0]), sorted(rows[3]))
