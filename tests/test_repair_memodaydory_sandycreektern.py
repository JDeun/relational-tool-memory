import unittest

import rtm_repair_memodaydory_sandycreektern as m


class TestStudy(unittest.TestCase):
    def test_routes(self):
        trained = m.a.c.fit(199156001 + 50)
        for k in range(8):
            m.trial(199156001 + 100 * k, k, trained, 32)

    def test_quota(self):
        z = 199156093
        R, _, _, port = m.b.w.world(z, 5)
        counts = [0, 0]

        def counted(target, arm):
            fn = port(target, arm)

            def ask(bits, idx):
                counts[int(target)] += len(bits)
                return fn(bits, idx)

            return ask

        _got, _ref, n = m.check(z, R, counted)
        self.assertEqual(counts, [96, 2 * n])
        self.assertLessEqual(sum(counts), 384)
