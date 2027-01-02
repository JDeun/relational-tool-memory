import unittest

import rtm_repair_memodaydory_petrel as p


class Filter(unittest.TestCase):
    def test_neutral(self):
        self.assertEqual(p.update(0, 1, 1, -1), 0)

    def test_reset(self):
        for v in p.S:
            self.assertEqual(p.update(v, 1, -1, -1), -p.R)

    def test_sign(self):
        self.assertEqual(p.update(p.R, -1, 1, -1), -(p.R**2))

    def test_noise(self):
        self.assertEqual(p.audit(1, p.Q(1, 3))["optimal"], "2/3")

    def test_limit(self):
        with self.assertRaises(ValueError):
            p.audit(1, p.Q(0))
