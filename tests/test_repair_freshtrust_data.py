import unittest

import numpy as np
import rtm_repair_farbank_tools as tools
import rtm_repair_freshtrust_data as data
from rtm_repair_freshtrust_inputs import bank


class Data(unittest.TestCase):
    def test_separate_randomization(self):
        a, b, c = data.SEEDS
        base = data.prior.panel(bank(), tools=tools, seeds=(a, b, c))
        for i, k in enumerate(("example", "index", "order")):
            seeds = list(data.SEEDS)
            seeds[i] += 20
            new = data.prior.panel(bank(), tools=tools, seeds=seeds)
            self.assertFalse(np.array_equal(new[k], base[k]))
            for field in ("historyExample", "receipt", "historyIndex"):
                np.testing.assert_array_equal(new[field], base[field])
            if i != 1:
                np.testing.assert_array_equal(base["index"], new["index"])
            if i == 2:
                np.testing.assert_array_equal(base["example"], new["example"])

    def test_schema(self):
        meta, d = data.report()
        self.assertEqual(meta["sources"], [data.PINS[7117], data.PINS[7126]])
        self.assertEqual(len(set(d["example"][:, 0])), 128)
        self.assertEqual(len(set(d["historyExample"][:, 0])), 32)
        self.assertFalse(set(d["example"][:, 0]) & set(d["historyExample"][:, 0]))
        self.assertEqual(d["general"].shape, (24,))
        self.assertEqual(d["beta"].shape, (20,))
        self.assertEqual(d["gram"].shape, (16, 4, 4, 4))
        self.assertEqual(d["cross"].shape, (128, 4, 4))
