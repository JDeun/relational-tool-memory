import unittest

import rtm_repair_memodaynotice_text as text
from rtm_repair_memodaybranch_live import prefills
from test_repair_memodayplatform_text import Tokenizer


class Prompts(unittest.TestCase):
    def test_source_identity_both_languages(self):
        tok = Tokenizer()
        for i in range(4):
            for b in (0, 1):
                lines, writes, dest = prefills(tok, i, b, range(7), text)
                self.assertEqual(
                    {k: tok.decode([lines[k][v]]) for k, v in writes},
                    {1: "A", 2: "B", 5: "BA"[b], 6: "AB"[b]},
                )
                self.assertEqual(tok.decode([line[dest] for line in lines]), "???AB??")
                self.assertTrue(all(line[:-1] == lines[0][:-1] for line in lines))

    def test_balanced_codes(self):
        tok = Tokenizer()
        for i in (0, 1):
            for flag in (0, 1):
                lines = text.suffix(tok, i, "question?", ("alpha", "beta"), flag)
                left, right = map(tok.decode, lines)
                self.assertEqual(left.index("alpha") > left.index("beta"), bool(flag))
                self.assertEqual(left.translate(str.maketrans("12", "21")), right)
                self.assertEqual(sum(a != b for a, b in zip(*lines, strict=True)), 2)
                for line in text.direct(tok, i, "question?", "beta"):
                    self.assertIn("beta", tok.decode(line))
                    self.assertNotIn("alpha", tok.decode(line))
