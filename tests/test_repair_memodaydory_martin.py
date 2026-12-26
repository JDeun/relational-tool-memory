import unittest

import rtm_repair_memodaydory_martin as m


class Martin(unittest.TestCase):
    def test_small(self):
        d = m.calibrate(1755198, 3)
        self.assertEqual(d["fit"]["counts"], [3] * 16)
        self.assertEqual(d["seed"], d["teacher"]["seed"])
        self.assertEqual(len(d["raw"]["rows"]), 48)

    def test_empty(self):
        with self.assertRaises(ValueError):
            m.calibrate(1755199, 0)
