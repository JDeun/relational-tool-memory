"""Rehearse the prospective inference pipeline on the already open archive."""

import unittest
from unittest.mock import patch

import numpy as np
import rtm_carry_transfer_prospective_frozen as frozen
import torch

study = frozen.study
large = frozen.large
model = frozen.model


class ProspectiveReplay(unittest.TestCase):
    def test_new_paths(self):
        p = study.paths(256)
        q = study.features.paths(256)
        self.assertTrue(np.any(p[:, 1:9] != q[:, 1:9]))
        np.testing.assert_array_equal(p[:, 9:], q[:, 9:])
        np.testing.assert_array_equal(p[:, 0], 0)
        np.testing.assert_array_equal(p, study.paths(256))

    def test_fixed_replay(self):
        threads = torch.get_num_threads()
        self.addCleanup(torch.set_num_threads, threads)
        torch.set_num_threads(1)
        original = study.features.panel
        with (
            patch.object(study, "panel", original),
            patch.object(study, "paths", study.features.paths),
            patch.object(study, "PATH", study.features.PATH),
            patch.object(study, "FROZEN", study.small.PATH),
            patch.object(large, "PATH", large.read.PATH),
            patch.object(
                model.size.trial.trial,
                "evidence",
                side_effect=AssertionError("No targets during inference"),
            ),
        ):
            p = frozen.prepare(frozen.sha(large.PATH), frozen.sha(study.FROZEN))
        with np.load(model.PATH, allow_pickle=False) as old:
            for name in old.files:
                np.testing.assert_array_equal(p[name], old[name])
        with np.load(frozen.twins.PATH, allow_pickle=False) as old:
            np.testing.assert_array_equal(p["pairs"], old["pairs"])
            self.assertEqual(p["eligible"], old["candidateCount"])
