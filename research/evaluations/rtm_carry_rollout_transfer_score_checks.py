"""Guard the three-model requirement, reader axes and path identity before scoring."""

import unittest
from unittest.mock import patch

import numpy as np
import rtm_carry_rollout_transfer_score as study


class TransferScoreChecks(unittest.TestCase):
    def test_reject_incomplete_or_invalid(self):
        readers = study.models
        z = np.zeros((3, 128, 64))
        preds = {m + "_" + k: z for m in readers for k in study.modes}
        self.assertEqual(len(study.unpack(preds, readers)), 9)
        key = next(iter(preds))
        for wrong in (np.full_like(z, np.nan), z + 1.1, z[:2], z - 0.5):
            with self.assertRaises(AssertionError):
                study.unpack(preds | {key: wrong}, readers)
        preds.pop(key)
        with self.assertRaises(AssertionError):
            study.unpack(preds, readers)

    def test_hash_before_replay(self):
        with (
            patch.object(study.seal.b.fresh, "read", return_value={"run": 1639}),
            patch.object(study.seal, "prepare", side_effect=RuntimeError),
            self.assertRaises(AssertionError),
        ):
            study.read("incorrect")

    def test_control_axes(self):
        data = study.seal.b.fresh.read(study.source.DIRECT)
        self.assertEqual(study.seal.trial.digest(data), study.seal.CONTROL)
        pred = dict(data["predictions"])
        off = np.asarray(pred.pop("removed"))
        paths, hit = study.source.score.load()
        np.testing.assert_allclose(paths[1, 4], off, atol=1e-12, rtol=0)
        self.assertEqual(hit.sum(), 3072)
        for v in study.unpack(pred, ("linear", "bilinear")).values():
            np.testing.assert_allclose(v[..., 0], off[..., 0], atol=1e-10, rtol=0)
        earlier = study.prior.reference("1630-identify", study.OLD)
        for m in study.models:
            self.assertEqual(len(study.prior.controls(earlier[m], "r1630", 441)), 442)
