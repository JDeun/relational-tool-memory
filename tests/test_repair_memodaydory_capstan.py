import unittest

import rtm_repair_memodaydory_capstan as m


class TestCapstan(unittest.TestCase):
    def test_fresh(self):
        self.assertEqual(len(m.SEEDS), 4)
        self.assertTrue(set(m.SEEDS).isdisjoint(m.g.SEEDS))
        self.assertTrue(set(m.SEEDS).isdisjoint(m.d.ch.SEEDS))

    def test_both_strict(self):
        v = {
            "plainInternal": {"distance": 1.0, "n": 8, "raw": {"offTie": 2}},
            "internal": {"distance": 0.5, "n": 8, "raw": {"offTie": 2}},
        }
        self.assertFalse(m.condition(v)["improved"])
        v["internal"]["raw"]["offTie"] = 1
        self.assertTrue(m.condition(v)["improved"])
        v["internal"]["distance"] = 2.0
        self.assertFalse(m.condition(v)["improved"])
