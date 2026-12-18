"""Verify independent assembly against the open development archives and both gates."""

import unittest

import numpy as np
import rtm_carry_online_trial as trial
import torch

seal = trial.seal
frozen = seal.frozen


class IndependentRecovery(unittest.TestCase):
    def test_manifest(self):
        files = seal.paths()
        self.assertIn(frozen.PATH, files)
        self.assertIn(frozen.TRAIN, files)
        self.assertIn(seal.read.COND, files)

    def test_replay(self):
        self.addCleanup(torch.set_num_threads, torch.get_num_threads())
        torch.set_num_threads(1)
        model = frozen.model
        with (
            np.load(model.inputs.PATH) as f,
            np.load(model.PATH) as a,
            np.load(frozen.conditional.PATH) as c,
            np.load(frozen.conditional.WEIGHTS) as w,
            np.load(frozen.TRAIN) as train,
            np.load(frozen.read.large.PATH) as b,
            np.load(frozen.conditional.bias.scale.PATH) as scale,
        ):
            data = {
                k: f["test_" + k] for k in ("mass", "hit", "keep", "steps", "flips")
            }
            data["exact"] = a["forecast"][-1]
            avg = frozen.conditional.bias.means(torch.from_numpy(train["scores"]))[1]
            pred = frozen.assemble(
                data,
                torch.from_numpy(c["scores"]),
                torch.from_numpy(a["scores"][[0, 5]]),
                torch.from_numpy(b["scores"][[0, 3]]),
                torch.from_numpy(a["scores"][4]),
                torch.from_numpy(w["avg"]),
                avg,
            )
            np.testing.assert_allclose(pred[:11], c["forecast"], rtol=0, atol=1e-12)
            for j, k in enumerate(frozen.AUX):
                for m, i in zip(frozen.METHODS, (0, 6, 5), strict=True):
                    np.testing.assert_allclose(
                        pred[frozen.NAMES.index(k + "_" + m)],
                        scale["forecast"][j, i],
                        rtol=0,
                        atol=1e-12,
                    )
            with np.load(frozen.conditional.bias.FROZEN) as old:
                np.testing.assert_allclose(
                    pred[frozen.NAMES.index("ordinal")],
                    old["forecast"][3],
                    rtol=0,
                    atol=1e-12,
                )

    def test_decision(self):
        a = np.ones((len(frozen.NAMES), 128, 64)) * 0.4
        a[frozen.NAMES.index("internal")] = 0.2
        a[frozen.NAMES.index("small_internal")] = 0.3
        a[frozen.NAMES.index("ordinal")] = 0.25
        masks = np.ones(128, bool)
        phase = np.tile(np.arange(64) % 5, (128, 1))
        row = trial.evaluate(a, masks, phase, masks, seal.SEEDS[0])
        self.assertTrue(row["pass"])
        self.assertAlmostEqual(row["primary"]["internalOverOff"]["mean"], 0.1)
        self.assertAlmostEqual(row["primary"]["ordinalOverInternal"]["mean"], 0.05)
        row["histories"] = 24
        pair = {"usual": row, "shifted": row}
        self.assertEqual(trial.decide(pair), "replicated")
        row["primary"]["ordinalOverInternal"]["bounds"][0] = 0.0
        self.assertEqual(trial.decide(pair), "not_replicated")
        row["histories"] = 23
        self.assertEqual(trial.decide(pair), "insufficient")
