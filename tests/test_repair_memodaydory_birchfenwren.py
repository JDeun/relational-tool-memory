import unittest

import numpy as np
import rtm_repair_memodaydory_birchfenwren as a


class Clocks(unittest.TestCase):
    def test_dates(self):
        rng = a.stream(248166001, 4, 0)
        spans = set()
        for zone in a.TEST + a.TRAIN:
            for kind in (0, 1):
                for day in a.windows(zone, 2024)[kind][:2]:
                    for i in (0, 1):
                        q = a.make(rng, i, kind, (2024, 2025), [zone])
                        t = a.noon(day, a.ZoneInfo(zone))
                        q = a.Request(
                            i,
                            zone,
                            t.isoformat() if i == 0 else t.strftime("%Y%m%dT%H%M"),
                        )
                        for key in (0, 1):
                            value = a.run(q, key)
                            self.assertEqual(a.render(q, key), value)
                            self.assertEqual(a.decode(q, value), key if kind else -1)
                        spans.add(a.delta(q))
        self.assertEqual(spans, {0, 1800, -1800, 3600, -3600})

    def test_value(self):
        self.assertEqual(a.example(), [[10, 9, 8], 2])

    def test_decisions(self):
        seed = 248166001
        counts = a.train(seed)
        for k in range(8):
            board, service = next(a.suite(seed, k, n=1))
            z = a.trial(board, service, counts)
            self.assertEqual(len(service.receipts), len(a.ARMS))
            self.assertEqual(z[0]["direct"], z[0]["memory"])
            with self.assertRaises(AssertionError):
                service.ask("late", 1)

    def test_coincidence(self):
        seed = 248166001
        b, _ = next(a.suite(seed, 0, n=1))
        table = a.branches(b, a.recover(b.history), np.ones(64, int))
        self.assertEqual(int(table[0, 1].sum()), 0)
