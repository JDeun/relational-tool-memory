import unittest

import numpy as np
import rtm_repair_memogatehold_data as d


class Inputs(unittest.TestCase):
    def test_frozen(self):
        from rtm_repair_memogatehold_first import FIELDS as a
        from rtm_repair_memogatehold_first import pairs as first
        from rtm_repair_memogatehold_second import FIELDS as b
        from rtm_repair_memogatehold_second import pairs as second
        from rtm_repair_memomasknum_data import capture

        rows = (*first(), *second())
        fields = (*a, *b)
        self.assertEqual(len(set(fields)), 16)
        x = capture(rows)
        self.assertEqual(len(set(x["runs"][..., 0].flat)), 192)
        self.assertTrue((x["runs"][..., 1:].astype(np.int64) > 0).all())
        with self.assertRaisesRegex(ValueError, "Reused input"):
            d.base.build(rows, fields, [(7966, x)], {})
