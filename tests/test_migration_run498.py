import unittest

from rtm_migration_run498 import Reader, corrected, episode, source
from rtm_migration_tutor498 import OBS, collect, fit, teach
from rtm_order_dp498 import actions, plan


class Rules:
    def choose(self, node, stage, left, w, valid, lang, method):
        q = plan(node, stage, left, w, valid)
        return actions(node)[q.index(max(q))], list(q)


class Integration(unittest.TestCase):
    def test_counts(self):
        log = collect(seed=7, n=1)
        bank = fit(log)
        self.assertEqual(sum(bank[0, 1]), 18)
        self.assertEqual(sum(bank[0, -1]), 24)
        self.assertEqual(source(bank, log, 0, OBS[1], "absent"), bank[0, -1])
        self.assertEqual(max(source(bank, log, 0, OBS[1], "recent")), 97)
        row = next(teach(bank))
        self.assertEqual(len(row[1]), 41)

    def test_restore(self):
        log = collect(seed=2, n=1)
        bank = fit(log)
        dummy = (16, 1, 0, 7, False, "ko", "IS")
        bad, _clean, hs = corrected(dummy, OBS[0], OBS[1], bank, log, Rules())
        self.assertEqual(hs[:2], hs[2:])
        self.assertEqual(episode(dummy, OBS[1], "wrong", bank, log, Rules()), bad)

    def test_direct_copy(self):
        log = collect(seed=4, n=1)
        bank = fit(log)
        dummy = (16, 1, 0, 8, True, "ko", "SD")
        out = episode(dummy, OBS[0], "copy", bank, log, Reader(None, None, None))
        self.assertTrue(all(x["success"] for x in out["db"]))
        self.assertEqual([m[-1] for m in out["moves"]], ["BMXK", "BMXK"])
