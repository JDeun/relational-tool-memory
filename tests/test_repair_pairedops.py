"""R7246–7248. Synthetic independent replay and primary-only inference."""

import unittest
from contextlib import redirect_stdout
from io import StringIO
from unittest.mock import patch

import numpy as np
import rtm_repair_pairedops_policy as p
import rtm_repair_pairedops_score as score
import rtm_repair_pairedops_verify as verify
from rtm_repair_valuelate_run import capture
from test_repair_reliant_run import Net, tok


class PairedOps(unittest.TestCase):
    def setUp(self):
        self.index = np.tile(np.repeat(list(np.ndindex(8, 2, 2)), 4, axis=0), (3, 1, 1))

    def test_primary(self):
        votes = np.zeros((3, 2, 5, 128), np.int8)
        votes[2, :, 2] = 1 - 2 * self.index[2, :, 2]
        result = score.evaluate(votes, self.index)
        np.testing.assert_array_equal(result["p"], 1 / 256)
        np.testing.assert_array_equal(result["holm"], 6 / 256)
        self.assertTrue(result["both"])
        votes[:2, :, 2] = -votes[2, :, 2]
        revised = score.evaluate(votes, self.index)
        np.testing.assert_array_equal(revised["p"], result["p"])
        np.testing.assert_array_equal(revised["pooledNet"], -64)
        votes.fill(0)
        tie = score.evaluate(votes, self.index)
        np.testing.assert_array_equal(tie["p"], 1)
        self.assertFalse(tie["both"])

    def test_counts(self):
        votes = np.random.default_rng(7248).integers(-1, 2, (3, 2, 5, 128))
        result = score.evaluate(votes, self.index)
        for k, v in verify.check(votes, self.index).items():
            np.testing.assert_array_equal(result[k], v)
        np.testing.assert_allclose(
            score.holm(np.array([0.01, 0.01, 0.015, 0.11, 0.19, 0.8])),
            [0.06, 0.06, 0.06, 0.33, 0.38, 0.8],
        )

    def test_reports(self):
        data = p.value.challenge(
            {
                "beta": np.linspace(-0.5, 0.7, 20),
                "general": np.arange(24),
                "example": np.array(["old"]),
                "historyExample": np.array(["past"]),
            }
        )
        inputs = data | {
            "route": data["index"][:, :2],
            "variant": data["historyIndex"][:, 3],
        }
        with redirect_stdout(StringIO()):
            raw = capture(Net(), tok, [1, 2], inputs, "cpu")
        raw.update(
            ordinaryError=np.zeros(24),
            ordinaryFirst=np.arange(24),
            ordinaryLast=np.arange(24),
        )
        bank = np.random.default_rng(7246).integers(-1, 2, (2, 4, 68, 128))
        files = {}
        for n, src in p.PANELS:
            files[src.DEST] = (n, data)
            for i, name in enumerate(src.MODELS, n + 1):
                files[src.file(i, name)] = (i, raw)
            files[src.file(n + 3, "policy")] = (n + 3, {"bank": bank})
        pins = {n: str(n) for n in range(7186, 7249)}
        loaded = set()

        def load(path, pin):
            n, arrays = files[path]
            self.assertEqual(pin, pins[n])
            loaded.add(pin)
            return arrays

        with (
            patch.dict(p.PINS, pins, clear=True),
            patch.object(p.io, "load", load),
            patch.object(score, "LOCK", pins[7246]),
        ):
            for n, module in enumerate((p, score, verify), 7246):
                loaded.clear()
                meta, arrays = module.report()
                self.assertCountEqual(meta["sources"], loaded)
                self.assertEqual(meta["run"], n)
                files[module.DEST] = (n, arrays)
            data["index"][:, 2] ^= 1
            np.testing.assert_array_equal(
                p.report()[1]["choice"], files[p.DEST][1]["choice"]
            )
            with self.assertRaises(ValueError):
                verify.report()
