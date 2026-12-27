import unittest

import rtm_repair_memodaydory_whitedove as d


class Margins(unittest.TestCase):
    def test_match(self):
        self.assertEqual(d.audit(2, (3, 4), (3, 4))[0], (0, 0))
        self.assertEqual(d.audit(4, (4, 4), (4, 4))[0], (0, 0))
