import unittest

import rtm_repair_memodaydory_winterfieldpipit as m


class TestStudy(unittest.TestCase):
    def test_routes(self):
        trained = m.a.c.fit(198956001 + 50)
        for k in range(8):
            m.trial(198956001 + 100 * k, k, trained, 32)

    def test_no_observation_after_stop(self):
        z = 198956011
        R, _, _, port = m.b.w.world(z, 4)
        calls = []

        def wrapped(target, arm):
            fn = port(target, arm)

            def ask(bits, idx):
                calls.append(len(bits))
                return fn(bits, idx)

            return ask

        _pick, n = m.b.monitor(z, R, wrapped, True)
        self.assertEqual(sum(calls), 2 * n)
