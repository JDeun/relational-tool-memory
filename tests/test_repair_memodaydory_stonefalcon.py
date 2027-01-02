import unittest

import rtm_repair_memodaydory_stonefalcon as s


class Probes(unittest.TestCase):
    def test_budget(self):
        self.assertEqual(len(list(s.f.logs(("NN", "NN")))), 256)
        self.assertEqual(len(list(s.f.logs(("VN", "NV")))), 1024)
