import unittest

from rtm_repair_memolane_data import env, forced, report


class PublicInputs(unittest.TestCase):
    def test_prefix_and_quantity(self):
        d = report()[1]
        self.assertEqual(d["right"].shape, (32, 2))
        for i in range(32):
            t = str(d["transport"][i])
            site = str(d["site"][i])
            lane = str(d["preferred"][i])
            prefix = env.prefix(t, site)
            self.assertTrue(d["right"][i, 0].endswith(prefix))
            self.assertTrue(d["right"][i, 1].endswith(prefix + forced(t, lane)))
            self.assertEqual(forced(t, lane) + "5}}}", env.suffix(t, lane, 5))
            self.assertTrue(d["right"][i, 1].startswith("\n"))
            self.assertNotIn("{", d["left"][i])
