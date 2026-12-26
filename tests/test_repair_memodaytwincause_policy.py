import unittest

import numpy as np
import rtm_repair_memodaytwincause_data as data
from rtm_repair_memodaytwincause_direct import tables
from rtm_repair_memodaytwincause_fit import fit
from rtm_repair_memodaytwincause_policy import decisions, infer, plan
from rtm_repair_memodaytwincause_score import summarize


class ControlTest(unittest.TestCase):
    def test_pick_conflicts(self):
        d = np.zeros((8, 8), dtype=np.int64)
        for k in range(8):
            d[k, 8 - k :] = 1
        a = plan(d, *tables(0.45, 0.05))
        np.testing.assert_array_equal(
            np.take_along_axis(d, a, 1).sum(1), np.minimum(np.arange(8), 2)
        )

    def test_no_information(self):
        d = np.ones((1, 8), dtype=int)
        y = np.zeros((2, 1, 2), dtype=int)
        y[1] = 1
        p = infer(d, np.array([[0, 1]]), y, tables(0.3, 0.3)[1])
        np.testing.assert_allclose(p[:, :, 2:], 0.5)
        self.assertGreater(p[1, 0, 0], p[0, 0, 0])

    def test_freeze(self):
        sample = data.read(9037)
        w = fit(
            data.diff(sample["old"], sample["report"]),
            sample["actions"],
            sample["checked"],
            (sample["report"] ^ sample["truth"])[..., 0],
        )
        np.testing.assert_allclose(w["likelihood"].sum((2, 3)), 1)
        h = data.generate(20, 77, 0.5, 0.2)
        with data.Service(h) as db:
            rec = decisions(db, w, 1)
        np.testing.assert_array_equal(rec["plans"][0], rec["plans"][5])
        np.testing.assert_array_equal(rec["checks"][0], rec["checks"][5])
        self.assertFalse(rec["pred"][6].any())

    def test_reject_twin_leak(self):
        pred = np.zeros((4, 7, 2, 512, 8), dtype=int)
        pred[:, 6, 1, 0, 0] = 1
        truth = np.zeros((4, 2, 512, 8, 8), dtype=int)
        with self.assertRaises(ValueError):
            summarize({"pred": pred, "report": truth[:, 0]}, truth)
