import unittest

import rtm_repair_memodaydory_cloudhillauk as m


class TestStudy(unittest.TestCase):
    def test_routes(self):
        trained = m.a.c.fit(191556001)
        for k in range(8):
            m.trial(191556001 + 100 * k, k, trained, 32)

    def test_bank(self):
        fee, fail = m.prices(191556900, 2048)
        self.assertEqual(set(fee), {0.002, 0.006})
        self.assertEqual(set(fail), {0.0, 0.2})
