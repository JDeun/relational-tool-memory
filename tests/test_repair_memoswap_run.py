import unittest
from types import SimpleNamespace

import numpy as np
import rtm_repair_memoswap_run as m


class SwapTest(unittest.TestCase):
    def test_changed_headers(self):
        def encode(t, add_special_tokens):
            return SimpleNamespace(
                input_ids=([1] if add_special_tokens else []) + list(map(ord, t))
            )

        d = {
            "runs": np.tile(["(1,)", "'F'", "'S'"], (8, 3, 1)),
            "phrases": m.src.prior.phrases()[1],
        }
        a, b, c = m.prompts(encode, d)
        self.assertEqual((len(a), len(b), len(c)), (512, 512, 32))
        for x, y in zip(a, b, strict=True):
            diffs = [(chr(u), chr(v)) for u, v in zip(x, y, strict=True) if u != v]
            self.assertEqual(diffs, [("F", "S"), ("S", "F")])
        self.assertNotIn("(1,)", "".join(map(chr, c[2])))

        def merged(t, add_special_tokens):
            return encode(t.replace("call S", "call+"), add_special_tokens)

        with self.assertRaises(ValueError):
            m.prompts(merged, d)
