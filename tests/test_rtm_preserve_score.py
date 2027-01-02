import copy
import json
import unittest

import numpy as np
from rtm_preserve_score import TARGETS, audit_track, merge, metrics
from rtm_preserve_trial import run_world
from rtm_preserve_verify import check
from test_rtm_preserve_layer import example


class ScoreTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        branch = example()
        cls.model = {"base": branch.base.tolist(), "features": branch.features.tolist()}
        cls.trial = json.loads(json.dumps(run_world(branch, 29, "linked", 2)))
        cls.valid = check(29, "linked", 2, cls.trial["history"], cls.trial["events"])

    def test_check(self):
        rows = [audit_track(self.model, self.trial, self.valid, d) for d in (16, 48)]
        for s, t, w, m, _ in rows:
            self.assertEqual(s["table"]["joint"], 4)
            self.assertEqual(t["kernel_different"], 0)
            self.assertLess(w["protected"], 1e-8)
        self.assertEqual(rows[0][1]["actual_changes"], 0)
        self.assertEqual(rows[1][1]["refit_different"], 0)
        self.assertEqual(merge(rows * 24)["total"]["events"], 192)

    def test_changes(self):
        for key in ("journal", "predictions", "states", "provisional"):
            t = copy.deepcopy(self.trial)
            wave = t["tracks"]["48"]["waves"][1]
            if key == "journal":
                wave[key][0][0] = ""
            if key == "predictions":
                wave[key]["plain"] = "0"
            if key == "states":
                wave[key]["select"][0] += 0.25
            if key == "provisional":
                wave[key][0] += 1
            with self.assertRaises(AssertionError):
                audit_track(self.model, t, self.valid, 48)

    def test_counts(self):
        base = np.r_[np.ones(16, dtype=int), TARGETS]
        out = base.copy()
        out[[1, 9, 14, 20]] = 0
        m = metrics(out, base, base, np.ones(8), 1, 2)
        self.assertEqual(
            (
                m["joint"],
                m["anchor"],
                m["peer"],
                m["other"],
                m["lost"],
                m["general_lost"],
            ),
            (0, 0, 1, 11, 1, 1),
        )
