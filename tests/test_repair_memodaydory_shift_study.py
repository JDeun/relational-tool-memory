"""Only artificial trajectories, no real call data or predictions."""

import unittest
from unittest.mock import patch

import numpy as np

try:
    import torch
except ModuleNotFoundError:
    torch = None
else:
    import rtm_repair_memodaydory_shift_study as study


@unittest.skipIf(torch is None, "requires torch")
class DiagnosticTests(unittest.TestCase):
    def test_direction_is_relative_to_display_slot(self):
        rng = np.random.default_rng(988115)
        prior = rng.integers(2, size=(8, 8)).astype(bool)
        truth = rng.integers(2, size=(8, 8)).astype(bool)
        sign = truth[:, 1::2].astype(int) - truth[:, ::2]
        d = np.stack((-sign, sign), axis=2).reshape(8, 8)
        data = {
            "d": d,
            "a": abs(d),
            "strong": truth,
            "g": d,
            "b": d,
            "gain": np.zeros_like(d),
            "selected": truth,
            "delta": np.zeros((8, 8, 2)),
        }
        result = study.diagnosis(data, truth, prior, {"oracle": truth})
        for key in ("magnitude", "signed", "stability"):
            self.assertEqual(result[key], 32)
        data["d"] = -d
        r = study.diagnosis(data, truth, prior, {"oracle": truth})
        self.assertEqual(r["signed"], int((sign == 0).sum()))
        self.assertEqual(r["directionHits"], 0)

    def test_join_without_access_to_withheld_labels(self):
        rng = np.random.default_rng(988119)
        h = rng.standard_normal((7, 8, 16, 7)).astype(np.float32)
        y = rng.integers(2, size=(8, 16)).astype(bool)
        base = rng.standard_normal(y.shape)
        trained = study.train.fit(h, y)
        pred = study.train.predict(h, y, base)
        self.enterContext(
            patch.object(study.train, "prior", return_value=(h, base, y, None))
        )
        self.enterContext(patch.object(study.io, "load", return_value=pred))
        self.enterContext(patch.object(study, "maps", return_value=(None, trained)))
        from pathlib import Path

        result = study.training(Path("synthetic"))
        self.assertEqual(
            result["metrics"]["arms"]["recent"]["hits"],
            int((y[:, :8] == y[:, 8:]).sum()),
        )
        pred["arm_b"][1, 2] = not pred["arm_b"][1, 2]
        with self.assertRaises(ValueError):
            study.training(Path("synthetic"))

    def test_attribution_splits_route_and_actual_write(self):
        zeros = np.zeros((8, 8), bool)
        state = np.zeros((8, 8, 4), np.float32)
        raw = {
            k: state.copy() for k in ("h25", "positive", "erase", "delta", "reapply")
        }
        raw.update(
            {
                k: zeros.copy()
                for k in ("selected", "single_selected", "bad_selected", "gain")
            }
        )
        arms = {k: zeros.copy() for k in study.worker.ARMS}
        arms["positive"][0, 1] = arms["reapply"][0, 1] = True
        arms["read31"][0, 0] = True
        raw["selected"][0, 1] = True
        truth = zeros.copy()
        truth[0, 1] = True
        out = study.compare(arms, truth, raw)
        self.assertEqual(out["repaired"], 1)
        self.assertEqual(out["routingChange"], 1)
        self.assertEqual(out["narrowedMismatch"], 0)
        self.assertEqual(out["gainUnmatchedByListedScalars"], 1)
