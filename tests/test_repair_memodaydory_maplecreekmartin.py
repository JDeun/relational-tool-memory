import unittest
from unittest.mock import patch

import numpy as np
import rtm_repair_memodaydory_maplecreekmartin as b


class Revision(unittest.TestCase):
    def test_schedule(self):
        self.assertEqual(len(set(b.schedule())), 42)
        self.assertEqual(len(list(b.schedule())), 42)

    def test_reversal(self):
        seed = 233166001
        sizes = []
        for k in range(8):
            log = b.Record(seed + k * 100, k, "memory")
            sizes.append(len(log.ids))

            def state(log=log):
                return b.snapshot([log.log.C, log.log.y])

            initial = state()
            log.change(1, True)
            corrected = state()
            log.change(2, True)
            self.assertEqual(initial, state())
            log.change(3, True)
            self.assertEqual(corrected, state())
        self.assertEqual(sorted(sizes), [1, 1, 64, 64, 192, 192, 320, 320])

    def test_unchanged(self):
        seed = 233166002
        with patch.object(b, "execute", wraps=b.execute) as fun:
            _, _, _, F, old, _, _, _, _, take, bundle = b.collect(
                seed, 0, "memory", [[0.0]], None
            )
            chosen, _, signal, _ = b.revise(
                seed, "memory", [[0.0]], F, bundle, bundle[2], old, take
            )
            self.assertEqual(fun.call_count, 1)
            self.assertEqual(chosen, take)
            np.testing.assert_array_equal(old, signal)

    def test_equal(self):
        seed = 233166003
        model = b.unpack(b.train(seed)["params"])
        for k, n in ((0, 64), (7, 256), (3, 1024)):
            rows = {}
            for arm in b.ARMS:
                rec = []
                it, parts = b.episode(
                    seed + 100 * k, k, n, *model, arm, True, trace=rec
                )
                rows[arm] = it
                self.assertEqual(len(parts), 9)
                self.assertLessEqual(rec[5], rec[6])
                self.assertEqual(rec[6], 24 * it[1][4])
                if arm == "expanded":
                    self.assertEqual(rec[6], rec[5])
            for arm in ("expanded", "direct", "external"):
                self.assertEqual(rows["memory"], rows[arm])
        b.trial(seed, 0, 64, model)
        for sign in (-1, 1):
            b.trial(seed + 700, 7, 256, (*model[:-1], [[sign * 1.0e9]]))
