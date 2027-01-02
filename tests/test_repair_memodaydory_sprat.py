import unittest

import rtm_repair_memodaydory_sprat as f


class Sprat(unittest.TestCase):
    def test_threshold_applied_before_rounding(self):
        fits, discard = f.estimate([80, 81, 48, 47], [16] * 4)
        self.assertEqual(discard, [False, True, False, True])
        self.assertEqual(fits["candidate"], (10, 8, 6, 8))

    def test_shared_sample_weighting(self):
        fits, _ = f.estimate([96] * 4, [8] * 4)
        self.assertEqual(fits["pooled"], (10,) * 4)

    def test_rounding(self):
        self.assertEqual([f.rounded(x, 32) for x in (0, 5, 7, 32)], [1, 2, 4, 15])

    def test_wiring(self):
        seeds = f.schedule(4103001, 2)
        self.assertEqual(seeds[1]["refresh"], 4103016)
        self.assertEqual(len({i for s in seeds for i in s.values()}), 12)

    def test_old_calibration(self):
        seed = 4103001
        old = f.calibration(seed, f.OLD_N, f.aj.BASIC)
        fits, _ = f.estimate(old, [1, 2, 3, 4])
        self.assertEqual(fits["old"], f.aj.calibrate(seed, f.aj.BASIC))

    def test_fresh_calibration_is_per_environment(self):
        row = f.environment(f.schedule(4103001, 1)[0], f.aj.BASIC, 3)
        for name, a in row["arms"].items():
            fee = 0 if name == "old" else 1024
            self.assertEqual(a["before_refresh256"] - a["net256"], fee)
            self.assertEqual(sum(a[k] for k in f.aj.ACTIONS), 3)
        self.assertEqual(row["arms"]["candidate"]["action_changed"], 0)
