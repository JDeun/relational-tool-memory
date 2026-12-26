"""Check both primary criteria, support threshold and old panel replay."""

import json
import unittest
from unittest.mock import patch

import numpy as np
import rtm_carry_transfer_prospective_trial as test
import torch


class ProspectiveTrialChecks(unittest.TestCase):
    def test_threshold(self):
        a = {"histories": 64, "bounds": [[-1.0, -1e-8]]}
        b = {**a, "histories": 63}
        c = {**a, "bounds": [[-1.0, 0.0]]}
        self.assertEqual(test.decide(a, b, None), "insufficient")
        self.assertEqual(test.decide(b, a, None), "insufficient")
        self.assertEqual(test.decide(a, c, a), "replicated")
        self.assertEqual(test.decide(c, a, a), "not_replicated")
        self.assertEqual(test.decide(a, a, c), "not_replicated")
        self.assertEqual(test.decide(a, a, a), "replicated")

    def test_decomposition(self):
        rng = np.random.default_rng(207701)
        a, b = rng.random((2, 2, 48))
        y = rng.integers(0, 2, len(a[0]))
        forward = test.analysis.terms(a, b, y)
        reverse = test.analysis.terms(b, a, y)
        np.testing.assert_array_equal(forward, -reverse)
        np.testing.assert_allclose(
            forward[:, 0], forward[:, 1:].sum(1), rtol=0, atol=2e-15
        )

    def test_old_report(self):
        self.addCleanup(torch.set_num_threads, torch.get_num_threads())
        torch.set_num_threads(1)
        study = test.study
        model = study.model
        old = study.previous
        raw = old.panel.b.fresh.read(old.panel.PATH)
        data = model.panel.read(model.PATH)
        data["pairs"] = model.panel.read(test.analysis.test.twins.PATH)["pairs"]
        groups = model.groups(model.panel.read(model.features.PATH))[0]
        with (
            patch.object(test.seal, "target", old.seal.target),
            patch.object(test, "decode", old.decode),
            patch.object(test.seal, "SEEDS", old.seal.SEEDS),
        ):
            doc = test.report(raw["entries"], study.KEY, data, groups)
        bound = json.loads(
            model.PATH.with_name(
                "rtm-autoresearch-2062-twins-decomposition.json"
            ).read_text()
        )
        original = json.loads(
            model.PATH.with_name("rtm-autoresearch-2059-expire-trial.json").read_text()
        )
        for k in ("small", "large"):
            row = doc["rows"][k]
            self.assertEqual(row["policy"], original["rows"][k])
            self.assertEqual(row["contrast"], bound["rows"][k]["contrast"])
        self.assertEqual(doc["primary"], "replicated")
        self.assertFalse(doc["pass"])
