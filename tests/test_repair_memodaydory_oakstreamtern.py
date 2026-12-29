import unittest

import rtm_repair_memodaydory_oakstreamtern as m


class TestStudy(unittest.TestCase):
    def test_routes(self):
        trained = m.a.c.fit(191956001)
        for k in range(8):
            m.trial(191956001 + 100 * k, k, trained, 32)

    def test_dependencies(self):
        self.assertEqual(m.dep.edit(191956901, 32, 1).sum(), 1)
