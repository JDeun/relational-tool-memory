import unittest

import numpy as np
import rtm_repair_memodayvalve_data as data
from rtm_repair_memodaybulletin_first import ROWS as c
from rtm_repair_memodaybulletin_second import ROWS as d
from rtm_repair_memodaynotice_first import ROWS as a
from rtm_repair_memodaynotice_second import ROWS as b


class Panel(unittest.TestCase):
    def test_new_reports(self):
        _, x = data.report()
        self.assertTrue({"source", "target", "truth", "wording"}.isdisjoint(x))
        new = set(x["reports"].flat) | set(x["questions"])
        self.assertEqual(len(new), 576)
        self.assertTrue(new.isdisjoint(np.array(a + b + c + d).flat))
        bits, display, wording = data.layout()
        self.assertEqual(bits.shape, (64, 4, 2))
        np.testing.assert_array_equal(display.sum(1), 2)
        for pair, flags in zip(bits, wording, strict=True):
            np.testing.assert_array_equal(np.sort(pair @ [2, 1]), np.arange(4))
            np.testing.assert_array_equal(
                np.sort(2 * pair + flags, axis=0),
                np.repeat(np.arange(4)[:, None], 2, axis=1),
            )
