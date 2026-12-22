import unittest
from types import SimpleNamespace

import numpy as np
import rtm_repair_memobranch_data as d
import rtm_repair_memobranch_prompt as p


class CounterTest(unittest.TestCase):
    def test_color(self):
        def tok(t, add_special_tokens):
            return SimpleNamespace(
                input_ids=([1] if add_special_tokens else []) + list(map(ord, t))
            )

        x = d.sources()
        x["runs"] = np.tile(["(999999,)", "'u'", "'v'"], (32, 3, 1))
        main, a, b, colors = p.all_lines(tok, x)
        self.assertEqual(list(map(len, (main, a, b, colors))), [1024, 256, 256, 512])
        for j in range(0, 512, 8):
            self.assertEqual(colors[j], colors[j + 6])
            self.assertNotEqual(colors[j], colors[j + 2])
            self.assertNotIn("999999", "".join(map(chr, colors[j])))
        x["instructions"][0, 0, 0] = "bad"
        with self.assertRaises(ValueError):
            p.color_lines(tok, x)
