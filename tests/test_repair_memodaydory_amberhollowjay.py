import unittest
from datetime import datetime
from zoneinfo import ZoneInfo

import rtm_repair_memodaydory_amberhollowjay as m


class Order(unittest.TestCase):
    def test_physics(self):
        for name, month, day, delta in [
            ("America/New_York", 3, 10, 3600),
            ("Australia/Lord_Howe", 4, 7, -1800),
        ]:
            for gap, hour, sign in [(0, 0, -1), (-1, 0, 1), (-1, 12, 0)]:
                for h in (6, 12):
                    q = m.Call(
                        0,
                        datetime(2024, month, day + gap, hour, tzinfo=ZoneInfo(name)),
                        h * 3600,
                    )
                    u, v = m.pair(q)
                    self.assertEqual(u - v, sign * delta)
                    self.assertEqual((u, v), tuple(m.Clock.run(q, t) for t in range(2)))

    def test_ranges(self):
        seed = 250366001
        counts = m.train(seed)
        for k in range(8):
            z = m.validate(seed, k, counts)
            self.assertEqual(z["scores"]["memory"], z["scores"]["direct"])
            self.assertEqual(sum(q["n"] for q in z["ties"] if q), 24)

    def test_no_decode(self):
        q = m.Call(
            0, datetime(2024, 3, 9, 12, tzinfo=ZoneInfo("America/New_York")), 21600
        )
        with self.assertRaises(AssertionError):
            m.decode(q, m.pair(q)[0])
