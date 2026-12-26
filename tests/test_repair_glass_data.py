import unittest

import numpy as np
import rtm_repair_glass_data as panel
from rtm_repair_glass_en import EN
from rtm_repair_glass_ko import KO


class FreshRequests(unittest.TestCase):
    def test_prompts(self):
        _, data = panel.report()
        pair, side, lang, version = panel.keys()
        self.assertNotIn("side", data)
        old = panel.io.load(panel.parent.DEST, panel.PINS[6967])
        seen = {p.splitlines()[2] for p in old["prompt"].ravel()}
        for i, target in enumerate(pair[np.arange(64), side]):
            for text, short in zip(data["prompt"][i], data["route"][i], strict=True):
                self.assertEqual(text.replace(". State: pending", ""), short)
                query = text.splitlines()[2]
                self.assertNotIn(query, seen)
                self.assertEqual(
                    query.partition(": ")[2], (EN, KO)[lang[i]][target][version[i]]
                )
        np.testing.assert_array_equal(np.bincount(side), [32, 32])
        np.testing.assert_array_equal(np.bincount(pair.ravel()), 16)
