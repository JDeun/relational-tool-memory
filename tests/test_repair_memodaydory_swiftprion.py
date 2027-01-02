import unittest

import numpy as np
import rtm_repair_memodaydory_swiftprion as p


class Repair(unittest.TestCase):
    def test_patch(self):
        r = np.random.default_rng(989933)
        w = p.c.draw(r, 32, 3)
        system = (
            (None, p.a.params()),
            p.t.f.backbone(p.t.f.core.v.b.init(989934)[0]),
            {k: p.t.init(r) for k in p.MODES[:2]},
            None,
        )
        for kind in ("late", "error"):
            edited = p.edit(r, w, kind)
            self.assertEqual((edited[0][0] != edited[0][1]).sum(), len(edited[1]))
            for k in p.MODES:
                row = p.audit(system, edited, w.task, p.c.query(w), k)
                self.assertEqual(row["exact"], [1, 1, 1])
                self.assertEqual(row["target"][0] * 3, row["peer"][0])
