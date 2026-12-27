import unittest

import rtm_repair_memodaydory_rainquail as r


class Transfer(unittest.TestCase):
    def test_ignorance(self):
        self.assertEqual(r.fit([]), (1,) * 4)
        self.assertEqual(r.fit([30, 12]), r.fit([12, 30]))

    def test_reports(self):
        seq = next(r.f.logs(("VN", "VN")))
        self.assertEqual(
            r.predict((1,) * 4, r.table()[0][0])[0], r.f.decisions(r.f.mix(seq))
        )
