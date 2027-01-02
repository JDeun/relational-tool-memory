import unittest
from types import SimpleNamespace

import numpy as np
import rtm_repair_memobind_data as d
from rtm_repair_memobind_prompt import prompts


class PromptTest(unittest.TestCase):
    def test_roles(self):
        def tok(t, add_special_tokens):
            return SimpleNamespace(
                input_ids=([1] if add_special_tokens else []) + list(map(ord, t))
            )

        fields = d.sources()
        fields["runs"] = np.tile(["(78123,)", "'candidate'", "'other'"], (32, 3, 1))
        main, name, function, role = prompts(tok, fields)
        self.assertEqual(
            list(map(len, (main, name, function, role))), [1024, 256, 256, 1024]
        )
        self.assertTrue(all(78123 not in x for x in name))
        for g in (name, function, role):
            for x in g:
                text = "".join(map(chr, x))
                self.assertNotIn("78123", text)
                self.assertNotIn("candidate", text)
                self.assertNotIn("other'", text)
        self.assertIn("'candidate'", "".join(map(chr, main[0])))
        self.assertNotEqual(function[0], function[2])
        self.assertNotEqual(name[0], name[2])
