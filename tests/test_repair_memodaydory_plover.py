import unittest

import rtm_repair_memodaydory_plover as p


class Plover(unittest.TestCase):
    def test_rates(self):
        self.assertTrue(set(p.TEST).isdisjoint(p.k.f.TRAIN))

    def test_mismatch(self):
        with self.assertRaises(ValueError):
            p.compile_installation({"seed": 1, "fit": {"seed": 1}}, {"device": 2})
