"""Hand and generated checks for the frozen historical recheck diagnostic."""

import contextlib
import io
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import rtm_repair_memodaydory_slope_protect as run
from test_repair_memodaydory_slope_gram import source


class TestProtect(unittest.TestCase):
    def test_guarantee_and_concealment(self):
        codes = np.zeros(8, np.uint8)
        codes[0] = 16
        c = np.ones((8, 4, 2, 3))
        c[1, :, 1, 0] = -8
        c[5, :, 1, 1] = -7
        c[6, :, 1, 1] = -7
        c[2, :, 1, 2] = -6
        lower, ids = run.decide(c, codes, 0)
        np.testing.assert_array_equal(ids, [1, 5, 2])
        np.testing.assert_array_equal(lower[2, 2], 0)
        np.testing.assert_array_equal(lower, run.exhaustive(c, codes, 0))
        c[0] = 1e23
        np.testing.assert_array_equal(lower, run.decide(c, codes, 0)[0])
        codes[2] = 16
        with self.assertRaises(ValueError):
            run.decide(c, codes, 0)

    def test_repaired_or_abstained(self):
        codes = np.zeros((1, 2, 8), np.uint8)
        codes[:, :, 0] = 16
        codes[0, 1, 3] = 9
        choices = np.array([[[-1, -1, -1], [3, 1, 1]]])
        lower = np.ones((1, 2, 8, 3))
        lower[0, 1, 3, 0] = -2
        lower[0, 1, 1, 1:] = -3
        lower[0, 1, 2, 1] = -1
        heldout = np.array([[[4.0, 3.0, 2.0], [-2.0, -1.0, -1.0]]])
        result = run.summarize(
            codes, {"lower": lower, "choices": choices}, np.ones_like(heldout), heldout
        )
        self.assertEqual(result["rescued"], [1, 0, 0])
        self.assertEqual(result["withheldRisk"], [0, 1, 0])
        self.assertEqual(result["heldOutFailures"], [0, 0, 1])
        self.assertEqual(result["trainingFailures"], [0, 0, 0])

    def test_live_inputs_excluded(self):
        inputs, _, _, _ = source()
        mask = inputs[4] == 4
        for old, clean in zip(inputs[:4], run.available(inputs, 4)[:4], strict=True):
            self.assertFalse(clean[mask].any())
            np.testing.assert_array_equal(clean[~mask], old[~mask])

    def test_synthetic_archive(self):
        with tempfile.TemporaryDirectory() as d:
            archive = Path(d) / "prior.json"
            folder = Path(d) / "output"
            self.enterContext(patch.object(run, "ARCHIVE", archive))
            self.enterContext(patch.object(run.prior, "source", source))
            raw, _ = run.prior.replay(*source())
            with contextlib.redirect_stdout(io.StringIO()):
                run.io.save(archive, {}, raw)
                self.enterContext(patch.object(run, "SEAL", run.io.sha(archive)))
                run.collect(folder)
            result = run.audit(folder, run.io.sha(folder / "protect.json"))
            json.dumps(result, allow_nan=False)
            self.assertTrue(result["exactSigns"])
            self.assertEqual(result["trainingFailures"], [0, 0, 0])
            self.assertEqual(result["matched"], 848)
            inputs, _, codes, indices, archive = run.load_inputs()
            archive["hashes"][indices[0, 0], 0, 0, 0] ^= 1
            with self.assertRaises(ValueError):
                run.freeze(inputs, codes, indices, archive)
