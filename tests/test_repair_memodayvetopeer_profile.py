import unittest

from rtm_repair_memodayvetopeer_profile import enumerate_votes


class ProfileTest(unittest.TestCase):
    def test_all_input_orders(self):
        patterns, changed, margin = enumerate_votes([1.115, 0.6065])
        self.assertEqual(patterns, 2048)
        self.assertGreater(changed, 0)
        self.assertGreater(margin, 1e-12)

    def test_protection_with_wrong_direction(self):
        with self.assertRaises(AssertionError):
            enumerate_votes([1.0, -0.3])
