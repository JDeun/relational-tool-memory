import unittest

import rtm_repair_memodaydory_crowtit as m


def sample():
    return {
        "seeds": [1, 2, 3],
        "passes": True,
        "weighted": {
            name: {"task": {"net": 3}, **{k: {"net": 2} for k in m.CONTROLS}}
            for name in m.CHANNELS
        },
        "comparisons": {
            name: {k: {"per_wiring": [1, 1, 1], "min_leave": 1} for k in m.CONTROLS}
            for name in m.CHANNELS
        },
    }


class TestCrowtit(unittest.TestCase):
    def test_all_positive(self):
        self.assertTrue(m.replicated(sample()))

    def test_one_omission_ties(self):
        for name, key in (("shared", "c"), ("independent", "6"), ("shared", "0")):
            out = sample()
            out["comparisons"][name][key] = {"per_wiring": [3, 1, -1], "min_leave": 0}
            self.assertFalse(m.replicated(out))

    def test_recompute_deletion(self):
        out = sample()
        out["comparisons"]["independent"]["2"]["min_leave"] = 2
        with self.assertRaises(AssertionError):
            m.replicated(out)
