"""Independent fake panels for transfer, provenance and archive checks."""

from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch

import numpy as np
import rtm_repair_memodaydory_axis_panel as study


class Transfer(TestCase):
    def setUp(self):
        rng = np.random.default_rng(742)
        self.answers = {
            seed: (rng.random((8, 4, 2)) > 0.5,) for _, seed, _ in study.base.SOURCES
        }
        self.h = rng.standard_normal((96, 2, 13)).astype(np.float32)
        self.ref = np.zeros((96, 6), np.int64)
        self.ref[:, 0] = np.arange(96) // 32
        self.ref[:, 3] = np.arange(96) // 4
        self.sign = np.where(np.arange(96) % 2, -1, 1)
        previous = {
            "z": self.sign * 0.6,
            "orientation": rng.standard_normal((96, 2)) * 0.13,
        }
        for k in range(3):
            previous[f"orientation{k}"] = (
                rng.standard_normal(14).astype(np.float32) * 0.1
            )
        full = rng.standard_normal((2, 96, 2)).astype(np.float32)
        widths = rng.integers(8, 70, (24, 8), dtype=np.int64)
        self.enterContext(
            patch.object(
                study.base,
                "inputs",
                return_value=(self.h, self.ref, previous, full, widths),
            )
        )
        for module in (study.base, study):
            self.enterContext(patch.object(module, "targets", self.answers.__getitem__))

    def test_unseen_panel_omitted(self):
        w, c, p = study.held(self.h, self.ref, self.sign, "centered")
        self.answers[study.base.SOURCES[1][1]][0][:, :, 0] ^= True
        w2, c2, p2 = study.held(self.h, self.ref, self.sign, "centered")
        for x, y in ((w[1], w2[1]), (c[1], c2[1]), (p[32:64], p2[32:64])):
            self.assertTrue(study.aligned(x, y))
        self.assertFalse(study.aligned(c, c2))
        self.ref[0, 0] = 2
        with self.assertRaises(ValueError):
            study.held(self.h, self.ref, self.sign, "centered")

    def test_new_and_sealed_mock_inputs(self):
        with TemporaryDirectory() as t, patch.object(study.io, "ROOT", Path(t)):
            old = Path(t) / "rtm-dory2-compass-e89925c4b" / "compass.json"
            old.parent.mkdir()
            study.io.save(old, study.base.META, study.base.capture())
            new = Path(t) / "artificial.json"
            with patch.object(study, "PRIOR", study.io.sha(old)):
                study.io.save(new, study.META, study.capture())
                report = study.score(new, study.io.sha(new))
                self.assertTrue(report["oppositeUnchanged"])
                self.assertEqual(
                    report["weightsPerFold"]["centered"]["nonemptyBytes"], 14 * 16
                )
                self.assertEqual(
                    report["weightsPerFold"]["separate"]["nonemptyBytes"], 14 * 8
                )
                self.assertEqual(report["callsPerModel"]["diagnostic"], 96)
                with self.assertRaises(ValueError):
                    study.score(new, "mismatched")

    def test_byte_exact(self):
        with self.assertRaises(ArithmeticError):
            study.verify_duplicate({"x": np.array([-0.0])}, {"x": np.array([0.0])})
